"""Same float32 cosine and strict threshold as the audited structural analysis."""

import numpy as np


def similarities(vectors):
    z = np.array(vectors, dtype=np.float32, copy=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.isfinite(z).all() or np.any(norms == 0):
        raise ValueError('Invalid embeddings')
    z /= norms
    s = (z @ z.T).astype(np.float64)
    np.fill_diagonal(s, -np.inf)
    return s


def adjacency(s, theta):
    g = s > theta
    if not np.array_equal(g, g.T):
        raise ValueError('Asymmetric adjacency')
    return g


def stats(g):
    n = len(g)
    seen = set()
    sizes = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        size = 0
        while stack:
            x = stack.pop()
            size += 1
            for y in np.flatnonzero(g[x]):
                y = int(y)
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        sizes.append(size)
    lcc = max(sizes)
    degree = g.sum(axis=1)
    return {
        'n_nodes': n,
        'edges': int(degree.sum() // 2),
        'lcc': lcc,
        'components': len(sizes),
        'isolated': int((degree == 0).sum()),
        'chi_numerator': sum(x * x for x in sizes) - lcc * lcc,
    }
