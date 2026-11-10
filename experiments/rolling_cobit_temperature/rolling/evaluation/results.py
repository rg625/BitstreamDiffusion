"""results.csv / results.jsonl writers and the observed Pareto frontier."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

CSV_COLUMNS = [
    "timestamp_utc", "experiment", "dataset", "checkpoint", "split", "tag", "model_arch",
    "solver", "solver_kind", "substeps", "eta", "seed", "ramp", "churn_gamma", "churn_s_noise",
    "churn_sigma_min", "churn_sigma_max", "churn_token_evals",
    "nfe", "active_token_evals", "clean_token_evals",
    "num_samples", "genppl", "external_bpt", "entropy_nats", "real_genppl", "real_entropy_nats",
    "generation_wall_time_sec", "samples_per_sec", "lm_tokens_per_sec", "peak_mem_gib", "micro_batch_size",
    "world_size", "device_name", "window", "N", "D", "params", "cobit_sha",
    # provenance / reliability columns (2026-09-30); the jsonl carries every field
    "checkpoint_step", "ramp_source", "ramp_sha256", "ramp_builder", "rng_scheme", "self_condition", "self_condition_mode", "model_forwards",
    "commit_sigma", "churn_mode", "churn_cap", "grid_warp", "sigma_last", "genppl_log_se", "entropy_se",
    "max_query_sigma", "queries_above_train_sigma_max", "total_token_evals", "amp_dtype", "code_commit", "code_dirty",
    "sig_unused", "sig_rep1",
]

# a row's sampler identity: rows that differ in any of these are different operating points
OPERATING_POINT_KEYS = ("solver", "substeps", "eta", "churn_gamma", "churn_mode", "churn_sigma_min",
                        "churn_sigma_max", "churn_cap", "commit_sigma", "self_condition", "grid_warp", "ramp_sha256",
                        "ramp", "score_temp", "score_temp_readout", "logit_temp", "prior_power", "greedy")
_DEFAULTS = {"churn_gamma": 0.0, "churn_mode": "legacy", "churn_sigma_min": 0.0, "churn_sigma_max": float("inf"),
             "churn_cap": None, "commit_sigma": 0.0, "self_condition": True, "grid_warp": 1.0, "ramp_sha256": "",
             "ramp": "", "score_temp": 1.0, "score_temp_readout": "unsharpened",
             "logit_temp": 1.0, "prior_power": 1.0, "greedy": False}


def operating_point(r: Dict) -> tuple:
    """Hashable sampler identity of a result row (missing fields of older rows take their historical defaults)."""
    out = []
    for k in OPERATING_POINT_KEYS:
        v = r.get(k, _DEFAULTS.get(k))
        if k in ("substeps",):
            v = int(v)
        elif k in ("eta", "churn_gamma", "churn_sigma_min", "churn_sigma_max", "commit_sigma", "grid_warp",
                   "score_temp", "logit_temp", "prior_power"):
            v = float(v)
        elif k == "self_condition":
            v = str(r.get("self_condition_mode") or v).strip().lower()
            v = {"true": "carried", "1": "carried", "on": "carried", "false": "off", "0": "off", "none": "off"}.get(v, v)
        out.append(v)
    return tuple(out)


def append_rows(out_dir: Path, rows: Iterable[Dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    csv_path = out_dir / "results.csv"
    jsonl_path = out_dir / "results.jsonl"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})
    with open(jsonl_path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def read_rows(path: Path) -> List[Dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pareto_front(rows: Sequence[Dict], *, h_key: str = "entropy_nats", p_key: str = "genppl", tol: float = 1e-10) -> List[Dict]:
    """Non-dominated set: maximise entropy, minimise GenPPL; ties deduplicated."""
    clean = []
    for r in rows:
        h, p = float(r[h_key]), float(r[p_key])
        if not (h == h and p == p and p > 0 and p != float("inf")):
            continue
        clean.append((h, p, r))
    front = []
    for i, (h, p, r) in enumerate(clean):
        dominated = any(j != i and h2 >= h - tol and p2 <= p + tol and (h2 > h + tol or p2 < p - tol)
                        for j, (h2, p2, _) in enumerate(clean))
        if not dominated:
            front.append((h, p, r))
    seen, out = set(), []
    for h, p, r in sorted(front, key=lambda x: (x[0], x[1])):
        key = (round(h, 10), round(p, 10))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def group_by_operating_point(rows: Sequence[Dict]) -> List[Dict]:
    """Average seeds per operating point (:func:`operating_point`: solver, substeps, eta, churn, commit,
    self-conditioning, grid, ramp); never take per-seed extremes."""
    import numpy as np
    groups: Dict[tuple, List[Dict]] = {}
    for r in rows:
        groups.setdefault(operating_point(r), []).append(r)
    out = []
    for _, rs in groups.items():
        h = np.array([float(r["entropy_nats"]) for r in rs]); p = np.array([float(r["genppl"]) for r in rs])
        out.append({**rs[0], "seed_count": len(rs), "entropy_nats": float(h.mean()), "genppl": float(p.mean()),
                    "entropy_std": float(h.std(ddof=1)) if len(rs) > 1 else 0.0,
                    "genppl_std": float(p.std(ddof=1)) if len(rs) > 1 else 0.0})
    return sorted(out, key=lambda r: (r["solver"], int(r["substeps"]), float(r["eta"])))
