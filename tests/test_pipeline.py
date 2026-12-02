import contextlib
import io
import json
import tempfile
import threading
import unittest
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import load_data, jobs, run, read
from graph_builder import adjacency, stats
from prompt_builder import parse, build
from evaluator import agg


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *args):
        pass

    def send_json(self, p):
        b = json.dumps(p).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path != '/v1/models':
            self.send_error(404)
            return
        self.send_json({'data': [{'id': 'mock-model'}]})

    def do_POST(self):
        if self.path != '/v1/chat/completions':
            self.send_error(404)
            return
        p = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Handler.calls += 1
        assert (
            p['model'] == 'mock-model'
            and p['temperature'] == 0
            and p['max_tokens'] == 100
        )
        # First response invalid, subsequent requests valid. Synthetic only.
        ids = [1, 1, 2, 3, 4, 5, 6] if Handler.calls == 1 else [3, 2, 1]
        self.send_json(
            {
                'choices': [
                    {
                        'finish_reason': 'stop',
                        'message': {'content': json.dumps({'selected_sentences': ids})},
                    }
                ],
                'usage': {
                    'prompt_tokens': 123,
                    'completion_tokens': 25,
                    'total_tokens': 148,
                },
            }
        )


class TestPipeline(unittest.TestCase):
    def test_threshold_strict(self):
        s = np.array([[-np.inf, 0.6, 0.61], [0.6, -np.inf, 0.2], [0.61, 0.2, -np.inf]])
        g = adjacency(s, 0.6)
        self.assertEqual(stats(g)['edges'], 1)
        self.assertEqual(stats(g)['lcc'], 2)

    def test_parse(self):
        self.assertEqual(parse('{"selected_sentences":[3,1]}', 3, 2), [3, 1])
        for bad in [
            '{"selected_sentences":[1,1]}',
            '{"selected_sentences":[1,4]}',
            '{"selected_sentences":[true,2]}',
            '{"selected_sentences":[]}',
            '1, 2',
        ]:
            with self.assertRaises(ValueError):
                parse(bad, 3, 2)

    def test_appendix_a(self):
        g = np.array(
            [
                [False, True, False, False],
                [True, False, True, False],
                [False, True, False, False],
                [False, False, False, False],
            ]
        )
        m = build(['A', 'B', 'C', 'D'], 7, 'nap_fixo', g)
        self.assertEqual(
            m[1]['content'],
            'Guideline: On average, select 7 key sentences.\n\nContext: Each sentence is followed by its 1-hop neighbors.\n\nSentence 1: “A”\nNeighbors: Sentence 2\n\nSentence 2: “B”\nNeighbors: Sentence 1, 3\n\nSentence 3: “C”\nNeighbors: Sentence 2\n\nSentence 4: “D”\nNeighbors: None\n\nExpected Output Format:\n{ "selected_sentences": [1, 3, 5] }',
        )
        self.assertEqual(parse('{"selected_sentences":[1]}', 4, 7), [1])
        self.assertEqual(parse('{"selected_sentences":[1,2,3,4]}', 4, 7), [1, 2, 3, 4])

    def test_cohort(self):
        cfg = read(ROOT / 'config.json')
        docs, v = load_data(ROOT / 'data/piloto')
        self.assertEqual(len(docs), 20)
        self.assertEqual(sum(d['dataset'] == 'arxiv' for d in docs), 10)
        js = list(jobs(docs, v, cfg))
        self.assertEqual(len(js), 100)
        for d, c, t, gs, ms in js:
            if c == 'vanilla':
                self.assertNotIn('Neighbors:', ms[1]['content'])
            else:
                self.assertEqual(ms[1]['content'].count('\nNeighbors:'), d['n_nodes'])
            self.assertNotIn(d['reference'], ms[1]['content'])

    def test_aggregate(self):
        r = agg(
            [
                {'dataset': 'x', 'condition': 'a', 'rouge2': 0.2},
                {'dataset': 'x', 'condition': 'a', 'rouge2': 0.4},
            ],
            ['rouge2'],
            ['dataset', 'condition'],
        )[0]
        self.assertAlmostEqual(r['rouge2_mean'], 0.3)
        self.assertAlmostEqual(r['rouge2_variance'], 0.02)

    def test_mock_resume_and_invalid_response(self):
        Handler.calls = 0
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = read(ROOT / 'config.json')
                cfg.update(
                    data_dir=str(ROOT / 'data/piloto'),
                    output_dir=tmp,
                    model='mock-model',
                    base_url=f'http://127.0.0.1:{srv.server_port}/v1',
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run(cfg, limit=1), 1)
                    self.assertEqual(Handler.calls, 5)
                    self.assertEqual(run(cfg, limit=1), 0)
                    self.assertEqual(Handler.calls, 6)
                    self.assertEqual(run(cfg, limit=1), 0)
                    self.assertEqual(Handler.calls, 6)
                ds, _ = load_data(cfg['data_dir'])
                doc = ds[0]
                expected = ' '.join(doc['sentences'][:3])
                files = list(Path(tmp).glob('jobs/*/result.json'))
                self.assertEqual(len(files), 5)
                for f in files:
                    r = read(f)
                    self.assertEqual(r['summary'], expected)
                    self.assertEqual(r['prompt_tokens'], 123)
                    self.assertEqual(r['status'], 'ok')
                self.assertEqual(len(list(Path(tmp).glob('jobs/*/attempt_*.json'))), 6)
                cfg['temperature'] = 0.1
                with self.assertRaises(ValueError):
                    run(cfg, limit=1)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join()


if __name__ == '__main__':
    unittest.main()
