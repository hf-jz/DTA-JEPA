#!/usr/bin/env python3
"""Archive the protocols actually recorded in results/*.jsonl into configs/protocols.json.

The raw logs are the ground truth: each file may mix goal_gap / max_replans values
(push vs maze suites), so this records the full distribution instead of a single number.
"""

import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "configs", "protocols.json")

FILES = [
    "raw.jsonl", "ablation.jsonl", "stls_shape.jsonl", "stls_dyn.jsonl", "meta.jsonl",
    "parity_curves.jsonl", "parity_sweep.jsonl", "parity_cem.jsonl",
    "probe.jsonl", "probe_maze.jsonl",
]
KEYS = ("planner", "horizon", "opt_steps", "max_replans", "chunk", "goal_gap", "n_ep")


def main():
    out = {
        "schema_version": "1.0",
        "note": "Extracted from results/*.jsonl by scripts/archive_protocols.py; the logs are the ground truth.",
        "files": {},
    }
    for name in FILES:
        path = os.path.join(RES, name)
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        if not rows:
            continue
        rec = {
            "n_runs": len(rows),
            "methods": sorted({r.get("method") for r in rows}),
            "suites": sorted({r.get("suite") for r in rows}),
            "checkpoints": sorted({r.get("ckpt") for r in rows}),
            "seeds": sorted({r.get("seed") for r in rows}),
            "settings": {},
        }
        for k in KEYS:
            c = Counter(str(r.get(k)) for r in rows)
            rec["settings"][k] = {kk: vv for kk, vv in c.items()}
        out["files"][name] = rec
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
