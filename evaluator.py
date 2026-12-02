"""Evaluate successful outputs and paired differences, with no imputation for failures."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from main import read, load_data, atomic
from prepare_data import sha


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def agg(rows, metrics, group_cols):
    grouped = {}
    for r in rows:
        grouped.setdefault(tuple(r[k] for k in group_cols), []).append(r)
    res = []
    for key, group in sorted(grouped.items()):
        r = dict(zip(group_cols, key))
        r['n_documents'] = len(group)
        for m in metrics:
            vals = [x[m] for x in group if x.get(m) is not None]
            r[m + '_n'] = len(vals)
            r[m + '_mean'] = statistics.mean(vals) if vals else None
            r[m + '_std'] = statistics.stdev(vals) if len(vals) > 1 else None
            r[m + '_variance'] = statistics.variance(vals) if len(vals) > 1 else None
        res.append(r)
    return res


def evaluate(run_dir, device, bert, summac):
    from rouge_score import rouge_scorer

    run_dir = Path(run_dir)
    manifest = read(run_dir / 'run_manifest.json')
    cfg = manifest['config']
    data = Path(cfg['data_dir'])
    if any(sha(data / f) != v for f, v in manifest['data_sha256'].items()):
        raise ValueError('Source data has changed')
    docs, _ = load_data(data)
    by = {(d['dataset'], d['doc_id']): d for d in docs}
    rows = []
    refs = []
    preds = []
    sources = []
    scorer = rouge_scorer.RougeScorer(['rouge2', 'rougeL'], use_stemmer=True)
    expected = {
        (ds, doc, c) for ds, doc in manifest['cohort'] for c in cfg['conditions']
    }
    valid = set()
    for f in sorted((run_dir / 'jobs').glob('*/result.json')):
        r = read(f)
        key = (r['dataset'], r['doc_id'], r['condition'])
        if key not in expected:
            raise ValueError(f'Unexpected job {key}')
        if r['status'] != 'ok':
            continue
        if key in valid:
            raise ValueError('Duplicate job')
        valid.add(key)
        d = by[key[:2]]
        scores = scorer.score(d['reference'], r['summary'])
        row = {
            k: r.get(k)
            for k in [
                'dataset',
                'doc_id',
                'condition',
                'theta',
                'model',
                'prompt_tokens',
                'completion_tokens',
                'n_selected',
                'seconds',
            ]
        }
        row.update(
            {'rouge2': scores['rouge2'].fmeasure, 'rougeL': scores['rougeL'].fmeasure}
        )
        rows.append(row)
        refs.append(d['reference'])
        preds.append(r['summary'])
        sources.append(' '.join(d['sentences']))
    if not rows:
        raise ValueError('No successful summaries')
    metrics = ['rouge2', 'rougeL']
    meta = {
        'rouge': 'rouge-score F1, stemming enabled',
        'scales': 'quality metrics 0–1, not multiplied by 100',
        'expected_jobs': len(expected),
        'valid_jobs': len(valid),
        'missing_or_failed': sorted(expected - valid),
        'device': device,
        'bert_score': None,
        'summac': None,
    }
    if bert:
        from bert_score import score

        _, _, f1, model_hash = score(
            preds,
            refs,
            lang='en',
            model_type='roberta-large',
            device=device,
            batch_size=4,
            return_hash=True,
        )
        for r, v in zip(rows, f1.tolist()):
            r['bertscore_f1'] = v
        metrics.append('bertscore_f1')
        meta['bert_score'] = model_hash
    if summac:
        from summac.model_summac import SummaCConv

        model = SummaCConv(
            models=['vitc'],
            bins='percentile',
            granularity='sentence',
            nli_labels='e',
            device=device,
            start_file='default',
            agg='mean',
        )
        for i, (r, s, p) in enumerate(zip(rows, sources, preds), 1):
            r['summac_conv'] = float(model.score([s], [p])['scores'][0])
            print(f'SummaC {i}/{len(rows)}', flush=True)
        metrics.append('summac_conv')
        meta['summac'] = (
            'SummaCConv, vitc, percentile, sentence, e, mean; full source vs extractive summary'
        )
    metrics += ['prompt_tokens', 'completion_tokens', 'n_selected', 'seconds']
    out = run_dir / 'evaluation'
    out.mkdir(exist_ok=True)
    write_csv(out / 'per_document.csv', rows)
    write_csv(out / 'aggregate.csv', agg(rows, metrics, ['dataset', 'condition']))
    baseline = {
        (r['dataset'], r['doc_id']): r for r in rows if r['condition'] == 'nap_fixo'
    }
    paired = []
    for r in rows:
        if r['condition'] == 'nap_fixo':
            continue
        b = baseline.get((r['dataset'], r['doc_id']))
        if b is None:
            continue
        row = {k: r[k] for k in ['dataset', 'doc_id', 'condition']}
        for m in metrics:
            row['delta_' + m] = (
                r[m] - b[m] if r.get(m) is not None and b.get(m) is not None else None
            )
        paired.append(row)
    write_csv(out / 'paired_vs_nap_fixo.csv', paired)
    write_csv(
        out / 'paired_aggregate.csv',
        agg(paired, ['delta_' + m for m in metrics], ['dataset', 'condition']),
    )
    atomic(out / 'evaluation_manifest.json', meta)
    print(
        f'Evaluated {len(rows)}/{len(expected)} valid jobs, {len(paired)} pairs. Output: {out}'
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', default='results/piloto')
    p.add_argument('--device', default='cpu')
    p.add_argument('--bert', action='store_true')
    p.add_argument('--summac', action='store_true')
    a = p.parse_args()
    evaluate(a.run_dir, a.device, a.bert, a.summac)
