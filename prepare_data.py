"""Build a paired cohort from the original GraphML, embedding index/cache and audited thresholds."""

import argparse
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

NS = {'g': 'http://graphml.graphdrawing.org/xmlns'}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(base, output, count, seed):
    base, output = Path(base), Path(output)
    paths = {
        'graphs': base / 'graphs_.zip',
        'index': base / 'indice_embeddings.csv',
        'embeddings': base / 'embeddings_minilm.npy',
        'thresholds': base
        / 'scrum6_auditoria_politica_v1/resultados/resultados_400_politica_v1_auditados.csv',
    }
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    with paths['thresholds'].open() as f:
        rows = list(csv.DictReader(f))
    with paths['index'].open() as f:
        idx = {}
        for r in csv.DictReader(f):
            idx.setdefault((r['dataset'], int(r['doc_id'])), []).append(r)
    cache = np.load(paths['embeddings'], mmap_mode='r', allow_pickle=False)
    rng = random.Random(seed)
    selected = []
    for ds in ('arxiv', 'pubmed'):
        group = sorted(
            (r for r in rows if r['dataset'] == ds), key=lambda r: int(r['doc_id'])
        )
        if not 1 <= count <= len(group):
            raise ValueError(f'Invalid count for {ds}: {count}')
        selected.extend(
            sorted(rng.sample(group, count), key=lambda r: int(r['doc_id']))
        )
    output.mkdir(parents=True, exist_ok=True)
    docs = []
    vectors = []
    offset = 0
    with zipfile.ZipFile(paths['graphs']) as z:
        for r in selected:
            ds = r['dataset']
            did = int(r['doc_id'])
            key = (ds, did)
            root = ET.fromstring(z.read(f'graphs_{ds}/doc_{did:03}.graphml'))
            keys = {
                x.attrib['id']: x.attrib['attr.name'] for x in root.findall('g:key', NS)
            }
            graph = root.find('g:graph', NS)

            def data(el):
                return {
                    keys[x.attrib['key']]: x.text or ''
                    for x in el.findall('g:data', NS)
                }

            gd = data(graph)
            assert int(gd['doc_id']) == did
            nodes = {
                int(n.attrib['id']): data(n)['sentence']
                for n in graph.findall('g:node', NS)
            }
            inds = sorted(idx[key], key=lambda x: int(x['node_id']))
            ids = [int(x['node_id']) for x in inds]
            if (
                len(ids) != len(set(ids))
                or set(ids) != set(nodes)
                or len(ids) != int(r['n_nos'])
            ):
                raise ValueError(f'Node mismatch {key}')
            if any(x['vetor_valido'] != '1' for x in inds):
                raise ValueError(f'Invalid vector {key}')
            if not gd.get('golden_summary', '').strip():
                raise ValueError(f'Missing reference {key}')
            if any(not nodes[i].strip() for i in ids):
                raise ValueError(f'Empty node {key}')
            v = np.asarray(
                cache[[int(x['posicao_vetor']) for x in inds]], dtype=np.float32
            )
            if not np.isfinite(v).all() or np.any(np.linalg.norm(v, axis=1) == 0):
                raise ValueError(f'Invalid embeddings {key}')
            d = {
                'dataset': ds,
                'doc_id': did,
                'node_ids': ids,
                'sentences': [nodes[i] for i in ids],
                'reference': gd['golden_summary'],
                'offset': offset,
                'n_nodes': len(ids),
                'thresholds': {
                    c: float(r[col])
                    for c, col in [
                        ('nap_fixo', 'theta_fixo'),
                        ('nap_antes', 'theta_lcc_antes'),
                        ('nap_depois', 'theta_lcc_depois'),
                        ('nap_chi', 'theta_chi_estrela'),
                    ]
                },
                'audit': {
                    c: int(r[col])
                    for c, col in [
                        ('fixed_lcc', 's1_fixo_nos'),
                        ('before_lcc', 's1_antes_queda'),
                        ('after_lcc', 's1_depois_queda'),
                        ('chi_numerator', 'chi_numerador_max'),
                    ]
                },
                'policy_version': r['versao_politica'],
            }
            docs.append(d)
            vectors.append(v)
            offset += len(v)
    (output / 'documents.jsonl').write_text(
        ''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in docs),
        encoding='utf-8',
    )
    np.save(output / 'embeddings.npy', np.concatenate(vectors), allow_pickle=False)
    meta = {
        'seed': seed,
        'per_dataset': count,
        'documents': len(docs),
        'nodes': offset,
        'sources': {
            k: {'filename': p.name, 'sha256': sha(p)} for k, p in paths.items()
        },
        'cohort': [[d['dataset'], d['doc_id']] for d in docs],
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
        'reference_source': 'GraphML graph attribute golden_summary; not used in prompt',
    }
    (output / 'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Prepared {len(docs)} documents / {offset} nodes in {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('data/piloto'))
    p.add_argument('--per-dataset', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    prepare(a.source, a.output, a.per_dataset, a.seed)
