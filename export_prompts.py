"""Export actual message payloads and verify exact direct-neighbor lists, without API calls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from main import load_data, jobs, read, atomic, digest
from graph_builder import similarities, adjacency
from prompt_builder import SYSTEM_NAP, SYSTEM_VANILLA


def audit_and_export(config, output):
    cfg = read(config)
    docs, v = load_data(cfg['data_dir'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    previous = {}
    for d, c, t, gs, ms in jobs(docs, v, cfg):
        n = d['n_nodes']
        text = ms[1]['content']
        key = (d['dataset'], d['doc_id'])
        nap = c != 'vanilla'
        assert ms[0]['content'] == (SYSTEM_NAP if nap else SYSTEM_VANILLA)
        assert d['reference'] not in text
        if nap:
            # Rebuild the audited adjacency from the cached vectors;
            # exact comparisons of listed neighbor IDs against audited adjacency.
            s = similarities(v[d['offset'] : d['offset'] + n])
            g = adjacency(s, t)
            actual = [
                line for line in text.splitlines() if line.startswith('Neighbors: ')
            ]
            expected = [
                'Neighbors: '
                + (
                    'Sentence ' + ', '.join(str(j + 1) for j in range(n) if g[i, j])
                    if g[i].any()
                    else 'None'
                )
                for i in range(n)
            ]
            assert actual == expected, (key, c, 'neighbor mismatch')
            stripped = '\n'.join(
                line for line in text.splitlines() if not line.startswith('Neighbors: ')
            )
            if key in previous:
                assert previous[key] == stripped, (key, c, 'non-neighbor change')
            previous[key] = stripped
        # Verify all source sentences are preserved verbatim and ordered.
        cursor = 0
        for i, sentence in enumerate(d['sentences'], 1):
            label = f'Sentence {i}: “{sentence}”'
            found = text.find(label, cursor)
            assert found >= 0, (key, c, i)
            cursor = found + len(label)
        stem = f'{key[0]}_{key[1]:03}_{c}'
        atomic(output / (stem + '.json'), ms)
        (output / (stem + '.txt')).write_text(
            'SYSTEM\n' + ms[0]['content'] + '\n\nUSER\n' + text + '\n', encoding='utf-8'
        )
        rows.append(
            dict(
                dataset=key[0],
                doc_id=key[1],
                condition=c,
                theta=t,
                n_nodes=n,
                edges=gs['edges'] if gs else None,
                neighbor_references=2 * gs['edges'] if gs else None,
                characters=sum(len(m['content']) for m in ms),
                sha256=digest(ms),
                audit='PASS',
            )
        )
    with (output / 'audit.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} prompts exported and audited; no LLM requests.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.json')
    p.add_argument('--output', default='prompts')
    a = p.parse_args()
    audit_and_export(a.config, a.output)
