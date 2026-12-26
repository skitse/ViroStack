"""Does nearness pass for a soil effect? The table in README.md: python benchmark.py [RUNS]

Community and factor both vary in patches of the same size; the factor acts on the community or not.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import ordination as o


def one(job):
    seed, n, reach, effect = job
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(0, 1, (2, n))
    near = np.hypot(lat[:, None] - lat, lon[:, None] - lon)
    root = np.linalg.cholesky(np.exp(-near / reach) + 1e-6 * np.eye(n))
    factor = root @ rng.normal(size=(n, 1))
    level = root @ rng.normal(size=(n, 40)) + effect * factor @ rng.normal(size=(1, 40))
    level = np.exp(level + rng.normal(0, 1, 40)).T
    g = o.gower(o.bray_curtis(level / level.sum(axis=0)))
    orders = o.shuffle_rows(n, None, 199, rng)
    terms, _ = o.spatial_terms(lat, lon)
    chosen, _, _ = o.forward(terms[:, : n // 2], g, orders, 0.05, None, n // 5)
    held = o.basis(terms[:, chosen]) if chosen else None
    patterns = o.spatial_patterns(lat, lon)
    space = o.Space(patterns, rng.choice([-1.0, 1.0], (499, patterns.shape[1])), terms[:, chosen])
    tests = (o.fit(factor, g, orders).p, o.fit(factor, g, orders, held).p, o.spatial_p(factor, g, space))
    return [p <= 0.05 for p in tests]


def main(runs):
    print("samples\tpatch\teffect\talone\tspatial terms held\tused here")
    with ProcessPoolExecutor(4) as pool:
        for n in (15, 30, 60):
            for reach, effect in ((0.05, 0), (0.2, 0), (1, 0), (0.4, 0.35)):
                jobs = [(i, n, reach, effect) for i in range(runs)]
                rates = np.mean(list(pool.map(one, jobs, chunksize=10)), axis=0)
                print(n, reach, effect, *(f"{v:.1%}" for v in rates), sep="\t")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
