import argparse, csv, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
from graph_builder import similarities, adjacency, stats
from prompt_builder import build, parse
from lmstudio_client import LMStudio
from prepare_data import sha

CONDITIONS={'vanilla','nap_fixo','nap_antes','nap_depois','nap_chi'}

def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def digest(obj): return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def load_data(path):
    path=Path(path);docs=[json.loads(line) for line in (path/'documents.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()];v=np.load(path/'embeddings.npy',mmap_mode='r',allow_pickle=False)
    if not docs or len({(d['dataset'],d['doc_id']) for d in docs})!=len(docs): raise ValueError('Empty or duplicate cohort')
    offset=0
    for d in docs:
        n=d['n_nodes']
        if d['offset']!=offset or n!=len(d['sentences']) or n!=len(d['node_ids']): raise ValueError('Data alignment')
        offset+=n
    if offset!=len(v): raise ValueError('Embedding length mismatch')
    return docs,v

def jobs(docs,v,cfg):
    for d in docs:
        i,n=d['offset'],d['n_nodes'];s=similarities(v[i:i+n]);a=d['audit']
        for c in cfg['conditions']:
            g=None;t=None;gs=None
            if c!='vanilla':
                t=d['thresholds'][c];g=adjacency(s,t);gs=stats(g)
                key={'nap_fixo':'fixed_lcc','nap_antes':'before_lcc','nap_depois':'after_lcc','nap_chi':'chi_numerator'}[c]
                metric='chi_numerator' if c=='nap_chi' else 'lcc'
                if gs[metric]!=a[key]: raise ValueError(f'Audit mismatch {d["dataset"]}/{d["doc_id"]}/{c}: {gs[metric]} != {a[key]}')
            messages=build(d['sentences'],cfg['k'],c,g)
            yield d,c,t,gs,messages

def export(out):
    fields=['dataset','doc_id','condition','theta','model','status','selected_ids','n_selected','original_node_ids','summary','prompt_tokens','completion_tokens','total_tokens','seconds','finish_reason','error','prompt_sha256']
    rows=[]
    for f in sorted((out/'jobs').glob('*/result.json')):
        r=read(f);rows.append({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r.get(k),list) else r.get(k) for k in fields})
    if rows:
        tmp=out/'summaries.csv.tmp'
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        os.replace(tmp,out/'summaries.csv')
    return rows

def run(cfg,dry=False,limit=None):
    if cfg.get('protocol')!='paper_v2_appendix_a' or cfg['k']!=7 or cfg['temperature']!=0 or cfg['top_p']!=1 or cfg['max_tokens']!=100 or cfg['structured_output']:
        raise ValueError('Paper protocol requires k=7, temperature=0, top_p=1, max_tokens=100, no structured output constraint')
    if not cfg['conditions'] or set(cfg['conditions'])-CONDITIONS or len(set(cfg['conditions']))!=len(cfg['conditions']): raise ValueError('Invalid conditions')
    data=Path(cfg['data_dir']);docs,v=load_data(data)
    if limit is not None:
        if limit<1: raise ValueError('limit must be positive')
        docs=docs[:limit]
    if dry:
        count=0; maxchars=0
        for d,c,t,gs,messages in jobs(docs,v,cfg): count+=1;maxchars=max(maxchars,sum(len(m['content']) for m in messages))
        print(f'Dry-run OK: {len(docs)} documents, {count} prompts, graph audits passed. Largest prompt: {maxchars} characters (not tokens). No requests sent.');return
    if not cfg['model']: raise ValueError('Set model in config.json or use --model (see --list-models)')
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    # Lock prevents two runners overwriting the same result directory.
    lock=out/'.running.lock'
    try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError(f'Run lock exists: {lock}. Remove only after confirming no active run.')
    os.close(fd)
    try:
        manifest={'config':cfg,'data_sha256':{x:sha(data/x) for x in ['documents.jsonl','embeddings.npy','manifest.json']},'cohort':[[d['dataset'],d['doc_id']] for d in docs], 'code_sha256':{x:sha(Path(__file__).parent/x) for x in ['main.py','graph_builder.py','prompt_builder.py','lmstudio_client.py']}}
        m=out/'run_manifest.json'
        if m.exists() and read(m)!=manifest: raise RuntimeError('Run configuration/data/code changed. Choose a new output_dir; do not mix runs.')
        if not m.exists(): atomic(m,manifest)
        client=LMStudio(cfg)
        if cfg['model'] not in client.models(): raise ValueError('Model ID not listed by LM Studio; use --list-models')
        total=len(docs)*len(cfg['conditions']); ok=0; failed=0
        for j,(d,c,t,gs,messages) in enumerate(jobs(docs,v,cfg),1):
            dest=out/'jobs'/f'{d["dataset"]}_{d["doc_id"]:03}_{c}';dest.mkdir(parents=True,exist_ok=True)
            p=dest/'result.json'; ph=digest(messages)
            if p.exists() and read(p)['status']=='ok':
                if read(p)['prompt_sha256']!=ph: raise RuntimeError('Prompt changed')
                ok+=1; print(f'[{j}/{total}] resume {dest.name}',flush=True);continue
            attempt=len(list(dest.glob('attempt_*.json')))+1
            atomic(dest/'prompt.json',messages)
            r={'dataset':d['dataset'],'doc_id':d['doc_id'],'condition':c,'theta':t,'model':cfg['model'],'graph':gs,'prompt_sha256':ph,'status':'error','attempt':attempt}
            start=time.perf_counter()
            try:
                resp=client.complete(messages);r['response']=resp
                choice=resp['choices'][0];r['finish_reason']=choice.get('finish_reason');usage=resp.get('usage') or {}
                for field in ('prompt_tokens','completion_tokens','total_tokens'): r[field]=usage.get(field)
                if r['finish_reason']!='stop': raise ValueError(f'Incomplete or unsupported finish_reason: {r["finish_reason"]}')
                ids=parse(choice['message']['content'],d['n_nodes'],cfg['k']);r['selected_ids']=ids;r['n_selected']=len(ids);r['original_node_ids']=[d['node_ids'][i-1] for i in ids];r['summary']=' '.join(d['sentences'][i-1] for i in sorted(ids));r['status']='ok';ok+=1
            except Exception as e:
                r['error']=str(e);failed+=1
            r['seconds']=time.perf_counter()-start
            atomic(dest/f'attempt_{attempt:03}.json',r);atomic(p,r);export(out)
            print(f'[{j}/{total}] {dest.name}: {r["status"]}'+(f' — {r["error"]}' if r['status']=='error' else ''),flush=True)
        export(out);print(f'Finished: {ok} valid, {failed} failed. Retry errors by repeating the same command.');return failed
    finally: lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='config.json');p.add_argument('--model');p.add_argument('--base-url');p.add_argument('--output-dir');p.add_argument('--list-models',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--limit',type=int,help='Only first N docs (smoke test; use separate output directory)');a=p.parse_args();cfg=read(a.config)
    for key in ['model','base_url','output_dir']:
        val=getattr(a,key)
        if val is not None:cfg[key]=val
    if a.list_models: print('\n'.join(LMStudio(cfg).models()))
    else: raise SystemExit(1 if run(cfg,a.dry_run,a.limit) else 0)
