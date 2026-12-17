"""Check the shard partition used by dtajepa.evaluate --shard: every job in exactly one shard."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dtajepa.evaluate import _shard_of


def main():
    keys = [(s, l, m, sd)
            for s in ("shape", "visual", "dyn", "layout")
            for l in ("a", "b")
            for m in ("frozen", "adajepa", "dtajepa")
            for sd in (0, 1)]
    for n in (1, 2, 3, 4, 8):
        buckets = {i: [] for i in range(n)}
        for k in keys:
            buckets[_shard_of(k, n)].append(k)
        flat = [k for v in buckets.values() for k in v]
        assert sorted(flat) == sorted(keys), "shard %d lost or duplicated a job" % n
        assert len(flat) == len(set(flat))
    assert all(_shard_of(k, 4) == _shard_of(k, 4) for k in keys), "not deterministic"
    print("shard partition ok: %d keys, n in {1,2,3,4,8}" % len(keys))


if __name__ == "__main__":
    main()
