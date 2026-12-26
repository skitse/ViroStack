"""False positives and power on made-up communities: the tables in README.md. python benchmark.py [REPLICATES]

Counts are negative binomial around log-normal abundances, with per-sample biological variation, and depth
can differ several-fold between the groups. A changed feature is multiplied in the second group.
"""

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import run

FEATURES = 200


def community(rng, units, fold, share, sparse, depth_ratio, one_way, blocks=False):
    """(counts, design, truly changed features)."""
    spread = 3.0 if sparse else 1.5
    base = np.exp(rng.normal(0, spread, FEATURES))
    changed = np.zeros(FEATURES, dtype=bool)
    if fold > 1:
        # Features of all abundances but the rarest, as nothing can be said about those.
        pool = np.argsort(base)[FEATURES // 4 :]
        changed[rng.choice(pool, int(share * FEATURES), replace=False)] = True
    sign = np.ones(FEATURES) if one_way else rng.choice([-1, 1], FEATURES)
    second = np.where(changed, base * float(fold) ** sign, base)
    level = np.stack([base] * units + [second] * units, axis=1)
    names = [f"s{i}" for i in range(2 * units)]
    frame = pd.DataFrame({"group": ["a"] * units + ["b"] * units}, index=names)
    if blocks:
        level = level * np.exp(np.tile(rng.normal(0, 0.8, (FEATURES, units)), (1, 2)))
        frame["block"] = [f"p{i}" for i in range(units)] * 2
    level = level * np.exp(rng.normal(0, 0.7, level.shape))
    depth = 20000 * np.exp(rng.normal(0, 0.25, 2 * units))
    depth[units:] *= depth_ratio
    counts = rng.poisson(rng.gamma(5, level / level.sum(axis=0) * depth / 5))
    table = pd.DataFrame(counts, columns=names, index=[f"f{i}" for i in range(FEATURES)], dtype=float)
    return table, frame, pd.Series(changed, index=table.index)


def scenario(number, replicates, options, root):
    """Rates over the replicates of one scenario."""
    rng = np.random.default_rng(1000 + number)
    jobs = []
    for i in range(replicates):
        counts, frame, changed = community(rng, **options)
        counts = counts[run.keep_features(counts, 0.2)[0]]
        folder = root / f"{number}-{i}"
        folder.mkdir()
        run.write_job(folder, counts, frame, [("b", "a")])
        jobs.append((folder, counts, frame, changed))
    run.fit([j[0] for j in jobs], 1, 32)
    rows = []
    for folder, counts, frame, changed in jobs:
        result = run.read_job(folder, counts, frame, 0.05).set_index("feature")
        truth = changed[result.index]
        for method, hits in (
            ("LinDA", result["linda_q"] <= 0.05),
            ("ALDEx2", result["aldex2_q"] <= 0.05),
            ("both", result["support"] == run.BOTH),
        ):
            rows.append(
                {
                    "method": method,
                    "any": bool((hits & ~truth).any()),
                    "fdr": (hits & ~truth).sum() / max(1, hits.sum()),
                    "power": (hits & truth).sum() / truth.sum() if truth.any() else np.nan,
                }
            )
    rates = pd.DataFrame(rows).groupby("method").mean()
    flat = {f"{m} {k}": rates.loc[m, k] for k in ("any", "fdr", "power") for m in ("LinDA", "ALDEx2", "both")}
    return {**options, **flat}


def main(replicates):
    plain = {"units": 6, "fold": 1, "share": 0, "sparse": False, "depth_ratio": 1, "one_way": False}
    scenarios = [
        {**plain, "units": n, "sparse": s, "depth_ratio": d}
        for n in (3, 4, 6, 12)
        for s in (False, True)
        for d in (1, 5)
    ]
    scenarios += [
        {**plain, "units": n, "fold": f, "share": 0.1, "sparse": s, "depth_ratio": d}
        for n in (4, 6, 12)
        for f in (4, 8)
        for s, d in ((False, 1), (True, 1), (True, 5))
    ]
    scenarios += [{**plain, "units": 12, "fold": 4, "share": q, "one_way": True} for q in (0.1, 0.3, 0.5)]
    scenarios += [{**plain, "units": 6, "fold": f, "share": 0.1, "blocks": True} for f in (1, 4)]
    with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(4) as pool:
        rows = list(
            pool.map(lambda job: scenario(job[0], replicates, job[1], Path(root)), enumerate(scenarios))
        )
    table = pd.DataFrame(rows)
    print(table.round(3).to_csv(sep="\t", index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
