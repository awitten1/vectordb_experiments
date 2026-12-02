#!/usr/bin/env python3
"""A large pool of Hacker News load queries, for runs where the index does not
fit in memory.

The dataset holds out only 10,000 real queries, and a benchmark cycling through
1,000 of them touches a small part of a 27.4M-node graph: the buffer pool would
only have to hold those queries' footprint, not the index. These queries are
for load only (no ground truth; recall still comes from the held-out queries):
random base rows, each moved off its own point by a random direction and
renormalized to unit length, so a query sits about as far from its nearest
base vector as a held-out query does from its own, and it never lands exactly
on an indexed point.

  bench/cloudlab/make_query_pool.py [--n 1000000] [--seed 7] [--out FILE]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import datasets  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", help="default: bench/data/<dataset>_loadpool_<n>.npy")
    args = p.parse_args()

    ds = datasets.load("hackernews", num_queries=1000)
    train, test, nbrs = ds.train, ds.test, ds.neighbors
    out = Path(args.out or datasets.DATA_DIR / f"{ds.name}_loadpool_{args.n}.npy")

    # How far a held-out query sits from its nearest base vector (L2, unit vectors).
    nn = np.linalg.norm(test.astype(np.float64) - np.asarray(train[nbrs[:, 0]], dtype=np.float64), axis=1)
    r = float(np.median(nn))
    print(f"held-out queries: nearest base vector at median L2 {r:.4f} "
          f"(p10 {np.percentile(nn, 10):.4f}, p90 {np.percentile(nn, 90):.4f})", file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    ids = np.sort(rng.choice(len(train), size=args.n, replace=False))
    pool = np.empty((args.n, train.shape[1]), dtype=np.float32)
    for lo in range(0, args.n, 100_000):
        base = np.asarray(train[ids[lo : lo + 100_000]], dtype=np.float64)
        noise = rng.standard_normal(base.shape)
        # Remove the component along the base vector, so the step is sideways.
        noise -= np.sum(noise * base, axis=1, keepdims=True) * base
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        # A sideways step of length t, renormalized, lands at chord distance
        # 2 sin(atan(t) / 2) from the base vector; pick t so that equals r.
        t = np.tan(2 * np.arcsin(r / 2))
        q = base + t * noise
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        pool[lo : lo + len(q)] = q
    # Shuffle, so each client's contiguous slice is a random sample.
    pool = pool[rng.permutation(args.n)]
    d = np.linalg.norm(pool[:1000].astype(np.float64), axis=1)
    assert np.allclose(d, 1, atol=1e-5), "pool vectors are not unit-norm"
    np.save(out, pool)
    print(f"wrote {args.n} load queries to {out} ({out.stat().st_size / 2**30:.2f} GiB), "
          f"each at L2 {r:.4f} from its base row", file=sys.stderr)


if __name__ == "__main__":
    main()
