"""OpenAI-compatible HTTP endpoints; no cloud client or secret in config."""

import json
import os
import time
import urllib.request
import urllib.error


class LMStudio:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg['base_url'].rstrip('/')

    def request(self, path, payload=None):
        headers = {'Content-Type': 'application/json'}
        token = os.environ.get('LM_API_TOKEN')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        data = None if payload is None else json.dumps(payload).encode()
        for attempt in range(self.cfg['http_retries'] + 1):
            try:
                req = urllib.request.Request(
                    self.base + path, data=data, headers=headers
                )
                with urllib.request.urlopen(
                    req, timeout=self.cfg['timeout_seconds']
                ) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors='replace')[:2000]
                if (
                    e.code not in (429, 500, 502, 503, 504)
                    or attempt == self.cfg['http_retries']
                ):
                    raise RuntimeError(f'HTTP {e.code}: {detail}') from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.cfg['http_retries']:
                    raise RuntimeError(f'Connection: {e}') from e
            time.sleep(2**attempt)

    def models(self):
        return [m['id'] for m in self.request('/models')['data']]

    def complete(self, messages):
        c = self.cfg
        payload = {
            'model': c['model'],
            'messages': messages,
            'temperature': c['temperature'],
            'top_p': c['top_p'],
            'max_tokens': c['max_tokens'],
            'stream': False,
            'frequency_penalty': 0.0,
            'presence_penalty': 0.0,
        }
        if c['structured_output']:
            payload['response_format'] = {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'extractive_summary',
                    'strict': True,
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'selected_sentences': {
                                'type': 'array',
                                'items': {'type': 'integer'},
                            }
                        },
                        'required': ['selected_sentences'],
                        'additionalProperties': False,
                    },
                },
            }
        return self.request('/chat/completions', payload)
