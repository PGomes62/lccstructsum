"""Paper v2, Appendix A: Vanilla and pure NAP. No masking or count constraint.
The paper does not specify exact API role boundaries or isolated-node notation;
we put System Instruction in system, remaining sections in user, and use None.
"""

import json

import numpy as np

SYSTEM_VANILLA = 'You are an expert in extractive summarization.\nYour task is to select the most important sentences from a document.'
SYSTEM_NAP = (
    SYSTEM_VANILLA
    + ' Use information about each sentence’s neighboring sentences to better reason about local context.'
)
OUTPUT = 'Expected Output Format:\n{ "selected_sentences": [1, 3, 5] }'


def build(sentences, k, condition, g=None):
    nap = condition in ('nap_fixo', 'nap_antes', 'nap_depois', 'nap_chi')
    if not nap and condition != 'vanilla':
        raise ValueError(condition)
    n = len(sentences)
    if nap and (
        g is None
        or g.shape != (n, n)
        or np.any(np.diag(g))
        or not np.array_equal(g, g.T)
    ):
        raise ValueError('Invalid undirected adjacency')
    blocks = [f'Guideline: On average, select {k} key sentences.']
    if nap:
        blocks.append('Context: Each sentence is followed by its 1-hop neighbors.')
    lines = []
    for i, s in enumerate(sentences, 1):
        line = f'Sentence {i}: “{s}”'
        if nap:
            ids = ', '.join(str(j + 1) for j in np.flatnonzero(g[i - 1]))
            line += '\nNeighbors: ' + ('Sentence ' + ids if ids else 'None')
        lines.append(line)
    blocks.append(('' if nap else 'Sentence List:\n') + '\n\n'.join(lines))
    blocks.append(OUTPUT)
    return [
        {'role': 'system', 'content': SYSTEM_NAP if nap else SYSTEM_VANILLA},
        {'role': 'user', 'content': '\n\n'.join(blocks)},
    ]


def parse(content, n, k):
    # k is the target average, not a required response length.
    s = content.strip()
    if s.startswith('```') and s.endswith('```'):
        lines = s.splitlines()
        if lines[0].lower() not in ('```', '```json'):
            raise ValueError('Unexpected code fence')
        s = '\n'.join(lines[1:-1])
    obj = json.loads(s)
    if not isinstance(obj, dict) or set(obj) != {'selected_sentences'}:
        raise ValueError('Wrong JSON keys')
    ids = obj['selected_sentences']
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) != int or not 1 <= i <= n for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            'Expected nonempty list of distinct valid sentence IDs; no exact count required'
        )
    return ids
