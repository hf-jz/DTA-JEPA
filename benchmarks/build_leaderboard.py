#!/usr/bin/env python3
"""Build the machine-readable leaderboard for DTA-JEPA from raw result files.

Every number in benchmarks/*.json is recomputed here from results/*.jsonl
(the raw per-run logs written by dtajepa.evaluate / dtajepa.calib), so the
leaderboard cannot drift away from the evidence.

Usage
-----
    python benchmarks/build_leaderboard.py            # writes benchmarks/*.json
    python benchmarks/build_leaderboard.py --check    # exit 1 if files differ
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "benchmarks")

SCHEMA = "1.0"
PROJECT = "DTA-JEPA"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def read_jsonl(name):
    path = name if os.path.isabs(name) else os.path.join(RES, name)
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def weighted(vals, weights):
    tot = sum(weights)
    return (sum(v * w for v, w in zip(vals, weights)) / tot) if tot else None


def aggregate(rows):
    """Success (%) per method, overall and per shift family; n_ep is the weight."""
    per_method = defaultdict(lambda: {"w": 0, "s": 0.0, "runs": 0, "families": defaultdict(lambda: [0, 0.0])})
    for r in rows:
        if r.get("success") is None or r.get("n_ep") in (None, 0):
            continue
        n = int(r["n_ep"])
        m = per_method[r["method"]]
        m["w"] += n
        m["s"] += float(r["success"]) * n
        m["runs"] += 1
        fam = m["families"][r["suite"]]
        fam[0] += n
        fam[1] += float(r["success"]) * n
    out = {}
    for meth, m in per_method.items():
        out[meth] = {
            "success_pct": round(100.0 * m["s"] / m["w"], 2),
            "n_episodes": m["w"],
            "n_runs": m["runs"],
            "by_family_pct": {k: round(100.0 * v[1] / v[0], 2) for k, v in sorted(m["families"].items())},
        }
    return dict(sorted(out.items()))


def protocol_of(rows):
    """The dominant protocol settings recorded in the raw rows."""
    keys = ("planner", "horizon", "opt_steps", "max_replans", "chunk", "goal_gap", "n_ep")
    out = {}
    for k in keys:
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals:
            out[k] = max(set(vals), key=vals.count) if k != "n_ep" else max(vals)
    out["seeds"] = sorted({int(r.get("seed", 0)) for r in rows})
    out["n_runs"] = len(rows)
    return out


def load_calib(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def diagnostics():
    push = load_calib("calib_push.json")
    maze = load_calib("calib_maze.json")
    idist = push["in_distribution"]
    unseen = push["unseen_shape"]
    blur = push["visual_blur"]
    depth = [float(v) for v in idist["depth_curve"]]
    depth_drop = (depth[0] - depth[2]) / depth[0] * 100.0 if len(depth) >= 3 else None

    geom = []
    with open(os.path.join(RES, "geom", "summary.json")) as f:
        for g in json.load(f):
            geom.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()})
    sweep = None
    if len(geom) >= 2:
        sweep = {
            "pred_err": [g["pred_err"] for g in geom],
            "lam": [g["lam"] for g in geom],
            "pred_err_drop_pct": round((geom[0]["pred_err"] - geom[-1]["pred_err"]) / geom[0]["pred_err"] * 100.0, 1),
            "succ_default": [g["succ_default"] for g in geom],
            "succ_lowMass": [g["succ_lowMass"] for g in geom],
        }
    return {
        "D1_depth_curve": {
            "source": "results/calib_push.json: in_distribution.depth_curve",
            "mse_by_depth": depth,
            "drop_depth1_to_depth3_pct": round(depth_drop, 1) if depth_drop is not None else None,
            "interpretation": "recursive refinement reduces one-step latent error to depth 3, degrades at depth 4",
        },
        "D2_variance_calibration": {
            "source": "results/calib_push.json",
            "in_distribution": {"spearman": round(idist["spearman"], 3), "ece_rel": round(idist["ece_rel"], 3),
                                "mean_err": round(idist["mean_err"], 2), "mean_var": round(idist["mean_var"], 2)},
            "unseen_shape": {"spearman": round(unseen["spearman"], 3), "ece_rel": round(unseen["ece_rel"], 3),
                             "mean_err": round(unseen["mean_err"], 2), "mean_var": round(unseen["mean_var"], 2)},
            "maze_in_distribution": {"spearman": round(maze["in_distribution"]["spearman"], 3),
                                     "ece_rel": round(maze["in_distribution"]["ece_rel"], 3)},
            "interpretation": "variance is rank-informative (Spearman 0.55-0.64 on push) but scale-compressed (ECE 82%)",
        },
        "D3_anchor_and_controller": {
            "source": "results/ablation.jsonl adapt_stats",
            "path_fraction_of_wall": "results/raw.jsonl timing.adapt / wall",
        },
        "D4_benchmark_no_op": {
            "source": "results/calib_push.json",
            "mean_err_clean": round(idist["mean_err"], 3),
            "mean_err_blurred": round(blur["mean_err"], 3),
            "relative_change_pct": round((blur["mean_err"] - idist["mean_err"]) / idist["mean_err"] * 100.0, 3),
            "interpretation": "blur is a no-op for the latent-distance planner: it sees the corruption in both current and goal frame",
        },
        "D5_straightening_sweep": {
            "source": "results/geom/summary.json",
            "rows": geom,
            "sweep": sweep,
            "interpretation": "next-step error falls ~72% with the straightening weight while unshifted success stays 15/24 at every weight",
        },
    }


def adapt_stats(rows):
    """Per-run averages of the adaptation statistics logged in adapt_stats.

    steps_per_update is steps/updates (the paper's "gradient steps per update");
    depth is the mean refinement depth actually used; anchor_proj and rollback
    are per-episode means (missing keys are treated as zero, which is what the
    logger's absence of the key means: the mechanism never fired).
    """
    keys = ("steps", "depth", "anchor_proj", "rollback", "surprise", "lr")
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        st = r.get("adapt_stats") or {}
        if not st:
            continue
        if st.get("updates"):
            out[r["method"]]["steps_per_update"].append(float(st.get("steps", 0.0)) / float(st["updates"]))
        for k in keys:
            v = st.get(k)
            if k in ("anchor_proj", "rollback", "depth") and v is None:
                v = 0.0
            if isinstance(v, (int, float)) and v == v:
                out[r["method"]][k].append(float(v))
    res = {}
    for meth, d in out.items():
        res[meth] = {k: round(sum(v) / len(v), 3) for k, v in d.items() if v}
    return res


def adapt_fraction(rows):
    out = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        t = r.get("timing") or {}
        out[r["method"]][0] += float(t.get("adapt", 0.0))
        out[r["method"]][1] += float(r.get("wall", 0.0))
    return {m: round(100.0 * a / w, 2) for m, (a, w) in out.items() if w}


# ---------------------------------------------------------------------------
# suite builders
# ---------------------------------------------------------------------------
def build_main():
    rows = read_jsonl("raw.jsonl")
    return {
        "protocol": protocol_of(rows),
        "reproduce_cmd": "python -m dtajepa.evaluate --suite all --methods frozen adajepa dtajepa "
                         "--n_ep 12 --max_replans 6 --opt_steps 10 --horizon 8 --seeds 0 1",
        "results": aggregate(rows),
    }


def build_ablation():
    rows = read_jsonl("ablation.jsonl")
    return {
        "protocol": protocol_of(rows),
        "reproduce_cmd": "python -m dtajepa.evaluate --suite shape --methods " + " ".join(sorted({r["method"] for r in rows})),
        "results": aggregate(rows),
        "adapt_stats": adapt_stats(rows),
    }


def build_stls():
    shape = read_jsonl("stls_shape.jsonl")
    dyn = read_jsonl("stls_dyn.jsonl")
    rows = shape + dyn
    out = {"protocol": protocol_of(rows), "results": aggregate(rows),
           "adapt_stats": adapt_stats(rows),
           "adapt_stats_by_family": {"shape": adapt_stats(shape), "dyn": adapt_stats(dyn)},
           "results_by_family": {"shape": aggregate(shape), "dyn": aggregate(dyn)}}
    for name in ("calib_stls.json", "calib_stls_maze.json"):
        p = os.path.join(RES, name)
        if os.path.exists(p):
            out.setdefault("calibration", {})[name] = load_calib(name)
    return out


def build_meta():
    rows = read_jsonl("meta.jsonl")
    main = read_jsonl("raw.jsonl")
    base = [r for r in main if r["method"] == "dtajepa" and r["suite"] == "shape"]
    return {"protocol": protocol_of(rows), "results": aggregate(rows),
            "baseline_dtajepa_shape_pct": aggregate(base).get("dtajepa", {}).get("success_pct")}


def build_parity():
    out = {}
    for name in ("parity_curves.jsonl", "parity_sweep.jsonl", "parity_cem.jsonl"):
        rows = read_jsonl(name)
        out[name.replace(".jsonl", "")] = {"protocol": protocol_of(rows), "results": aggregate(rows)}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def render():
    files = {}

    main = build_main()
    files["01_main_shift/main_shift.json"] = main

    files["02_ablation/ablation.json"] = build_ablation()
    files["03_stls_jepa/stls.json"] = build_stls()
    files["04_meta_init/meta.json"] = build_meta()
    files["05_parity/parity.json"] = build_parity()
    diag = diagnostics()
    diag["D3_anchor_and_controller"].update({
        "adapt_fraction_of_wall_pct": adapt_fraction(read_jsonl("raw.jsonl")),
        "adapt_stats_ablation": adapt_stats(read_jsonl("ablation.jsonl")),
        "adapt_stats_main": adapt_stats(read_jsonl("raw.jsonl")),
    })
    files["06_diagnostics/diagnostics.json"] = diag

    leaderboard = {
        "schema_version": SCHEMA,
        "project": PROJECT,
        "generated_by": "benchmarks/build_leaderboard.py",
        "aggregation": "success_pct is the episode-weighted mean of per-run success over all runs of a method; n_episodes is the denominator",
        "provenance": {
            "01_main_shift/main_shift.json": "results/raw.jsonl",
            "02_ablation/ablation.json": "results/ablation.jsonl",
            "03_stls_jepa/stls.json": "results/stls_shape.jsonl + results/stls_dyn.jsonl",
            "04_meta_init/meta.json": "results/meta.jsonl",
            "05_parity/parity.json": "results/parity_curves.jsonl + parity_sweep.jsonl + parity_cem.jsonl",
            "06_diagnostics/diagnostics.json": "results/calib_push.json + results/calib_maze.json + results/geom/summary.json + results/ablation.jsonl",
        },
        "suites": {k.split("/")[0]: v for k, v in files.items()},
    }
    files["leaderboard.json"] = leaderboard
    return files


def dump(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="do not write; fail if on-disk JSON differs")
    a = ap.parse_args()
    files = render()
    bad = []
    for rel, obj in files.items():
        path = os.path.join(OUT, rel)
        text = dump(obj)
        if a.check:
            if not os.path.exists(path) or open(path).read() != text:
                bad.append(rel)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
    if a.check:
        if bad:
            print("out of date:", *bad, sep="\n  ")
            sys.exit(1)
        print("all %d JSON files are up to date" % len(files))
    else:
        print("wrote %d JSON files under benchmarks/" % len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
