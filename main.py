"""Run and export extractive summarization experiments."""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from graph_builder import adjacency, similarities, stats
from lmstudio_client import LMStudio
from prepare_data import sha
from prompt_builder import build, parse

CONDITIONS = {
    'vanilla',
    'nap_fixo',
    'nap_antes',
    'nap_depois',
    'nap_chi',
}
AUDIT_KEYS = {
    'nap_fixo': 'fixed_lcc',
    'nap_antes': 'before_lcc',
    'nap_depois': 'after_lcc',
    'nap_chi': 'chi_numerator',
}
CSV_FIELDS = [
    'dataset',
    'doc_id',
    'condition',
    'theta',
    'model',
    'status',
    'selected_ids',
    'n_selected',
    'original_node_ids',
    'summary',
    'prompt_tokens',
    'completion_tokens',
    'total_tokens',
    'seconds',
    'finish_reason',
    'error',
    'prompt_sha256',
]


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    os.replace(tmp, path)


def digest(obj):
    serialized = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_data(path):
    path = Path(path)
    docs = [
        json.loads(line)
        for line in (path / 'documents.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    vectors = np.load(path / 'embeddings.npy', mmap_mode='r', allow_pickle=False)

    cohort = {(doc['dataset'], doc['doc_id']) for doc in docs}
    if not docs or len(cohort) != len(docs):
        raise ValueError('Empty or duplicate cohort')

    offset = 0
    for doc in docs:
        n_nodes = doc['n_nodes']
        if (
            doc['offset'] != offset
            or n_nodes != len(doc['sentences'])
            or n_nodes != len(doc['node_ids'])
        ):
            raise ValueError('Data alignment')
        offset += n_nodes

    if offset != len(vectors):
        raise ValueError('Embedding length mismatch')
    return docs, vectors


def jobs(docs, vectors, cfg):
    for doc in docs:
        offset, n_nodes = doc['offset'], doc['n_nodes']
        similarity = similarities(vectors[offset : offset + n_nodes])
        for condition in cfg['conditions']:
            threshold = graph_stats = graph = None
            if condition != 'vanilla':
                threshold = doc['thresholds'][condition]
                graph = adjacency(similarity, threshold)
                graph_stats = stats(graph)
                metric = 'chi_numerator' if condition == 'nap_chi' else 'lcc'
                expected = doc['audit'][AUDIT_KEYS[condition]]
                actual = graph_stats[metric]
                if actual != expected:
                    raise ValueError(
                        f'Audit mismatch {doc["dataset"]}/{doc["doc_id"]}/'
                        f'{condition}: {actual} != {expected}'
                    )

            messages = build(doc['sentences'], cfg['k'], condition, graph)
            yield doc, condition, threshold, graph_stats, messages


def export(out):
    rows = []
    for result_file in sorted((out / 'jobs').glob('*/result.json')):
        result = read(result_file)
        rows.append(
            {
                field: (
                    json.dumps(result[field], ensure_ascii=False)
                    if isinstance(result.get(field), list)
                    else result.get(field)
                )
                for field in CSV_FIELDS
            }
        )

    if rows:
        tmp = out / 'summaries.csv.tmp'
        with tmp.open('w', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, out / 'summaries.csv')
    return rows


def _validate_config(cfg):
    if (
        cfg.get('protocol') != 'paper_v2_appendix_a'
        or cfg['k'] != 7
        or cfg['temperature'] != 0
        or cfg['top_p'] != 1
        or cfg['max_tokens'] != 100
        or cfg['structured_output']
    ):
        raise ValueError(
            'Paper protocol requires k=7, temperature=0, top_p=1, '
            'max_tokens=100, no structured output constraint'
        )

    conditions = cfg['conditions']
    if (
        not conditions
        or set(conditions) - CONDITIONS
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError('Invalid conditions')


def _manifest(cfg, data, docs):
    return {
        'config': cfg,
        'data_sha256': {
            name: sha(data / name)
            for name in ('documents.jsonl', 'embeddings.npy', 'manifest.json')
        },
        'cohort': [[doc['dataset'], doc['doc_id']] for doc in docs],
        'code_sha256': {
            name: sha(Path(__file__).parent / name)
            for name in (
                'main.py',
                'graph_builder.py',
                'prompt_builder.py',
                'lmstudio_client.py',
            )
        },
    }


def _run_job(client, cfg, out, job, index, total):
    doc, condition, threshold, graph_stats, messages = job
    dest = out / 'jobs' / f'{doc["dataset"]}_{doc["doc_id"]:03}_{condition}'
    dest.mkdir(parents=True, exist_ok=True)
    result_file = dest / 'result.json'
    prompt_hash = digest(messages)

    if result_file.exists() and read(result_file)['status'] == 'ok':
        if read(result_file)['prompt_sha256'] != prompt_hash:
            raise RuntimeError('Prompt changed')
        print(f'[{index}/{total}] resume {dest.name}', flush=True)
        return True

    attempt = len(list(dest.glob('attempt_*.json'))) + 1
    atomic(dest / 'prompt.json', messages)
    result = {
        'dataset': doc['dataset'],
        'doc_id': doc['doc_id'],
        'condition': condition,
        'theta': threshold,
        'model': cfg['model'],
        'graph': graph_stats,
        'prompt_sha256': prompt_hash,
        'status': 'error',
        'attempt': attempt,
    }

    start = time.perf_counter()
    try:
        response = client.complete(messages)
        result['response'] = response
        choice = response['choices'][0]
        result['finish_reason'] = choice.get('finish_reason')
        usage = response.get('usage') or {}
        for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            result[field] = usage.get(field)
        if result['finish_reason'] != 'stop':
            raise ValueError(
                f'Incomplete or unsupported finish_reason: '
                f'{result["finish_reason"]}'
            )

        selected_ids = parse(choice['message']['content'], doc['n_nodes'], cfg['k'])
        result['selected_ids'] = selected_ids
        result['n_selected'] = len(selected_ids)
        result['original_node_ids'] = [
            doc['node_ids'][node_id - 1] for node_id in selected_ids
        ]
        result['summary'] = ' '.join(
            doc['sentences'][node_id - 1] for node_id in sorted(selected_ids)
        )
        result['status'] = 'ok'
    except Exception as exc:
        result['error'] = str(exc)

    result['seconds'] = time.perf_counter() - start
    atomic(dest / f'attempt_{attempt:03}.json', result)
    atomic(result_file, result)
    export(out)
    print(
        f'[{index}/{total}] {dest.name}: {result["status"]}'
        + (f' — {result["error"]}' if result['status'] == 'error' else ''),
        flush=True,
    )
    return result['status'] == 'ok'


def run(cfg, dry=False, limit=None):
    _validate_config(cfg)
    data = Path(cfg['data_dir'])
    docs, vectors = load_data(data)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        docs = docs[:limit]

    if dry:
        count = 0
        max_chars = 0
        for _, _, _, _, messages in jobs(docs, vectors, cfg):
            count += 1
            max_chars = max(
                max_chars, sum(len(message['content']) for message in messages)
            )
        print(
            f'Dry-run OK: {len(docs)} documents, {count} prompts, '
            f'graph audits passed. Largest prompt: {max_chars} characters '
            '(not tokens). No requests sent.'
        )
        return

    if not cfg['model']:
        raise ValueError('Set model in config.json or use --model (see --list-models)')

    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    # Lock prevents two runners overwriting the same result directory.
    lock = out / '.running.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f'Run lock exists: {lock}. Remove only after confirming no active run.'
        )
    os.close(fd)

    try:
        manifest = _manifest(cfg, data, docs)
        manifest_file = out / 'run_manifest.json'
        if manifest_file.exists() and read(manifest_file) != manifest:
            raise RuntimeError(
                'Run configuration/data/code changed. Choose a new output_dir; '
                'do not mix runs.'
            )
        if not manifest_file.exists():
            atomic(manifest_file, manifest)

        client = LMStudio(cfg)
        if cfg['model'] not in client.models():
            raise ValueError('Model ID not listed by LM Studio; use --list-models')

        total = len(docs) * len(cfg['conditions'])
        ok = failed = 0
        for index, job in enumerate(jobs(docs, vectors, cfg), 1):
            if _run_job(client, cfg, out, job, index, total):
                ok += 1
            else:
                failed += 1

        export(out)
        print(
            f'Finished: {ok} valid, {failed} failed. '
            'Retry errors by repeating the same command.'
        )
        return failed
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--model')
    parser.add_argument('--base-url')
    parser.add_argument('--output-dir')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument(
        '--limit',
        type=int,
        help='Only first N docs (smoke test; use separate output directory)',
    )
    args = parser.parse_args()
    cfg = read(args.config)

    for key in ('model', 'base_url', 'output_dir'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    if args.list_models:
        print('\n'.join(LMStudio(cfg).models()))
        return 0
    return 1 if run(cfg, args.dry_run, args.limit) else 0


if __name__ == '__main__':
    raise SystemExit(main())
