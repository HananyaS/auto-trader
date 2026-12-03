"""Append-only machine-readable trial log (§114, §144; red-team H3).

Every look at out-of-sample data is a trial. The DSR trial count is derived from this file, never
typed by hand. ``docs/RESEARCH_LOG.md`` stays the human narrative; this JSONL is the ledger.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

DEFAULT_LOG = Path("docs/trials.jsonl")
FAMILIES = (
    "label_configs",
    "model_free_sorts",
    "robustness_perturbations",
    "benchmarks",
    "gbm_walkforward",
    "power_planted",  # planted runs are logged but are NOT counted toward DSR (synthetic)
)
DSR_FAMILIES = tuple(f for f in FAMILIES if f != "power_planted")


def log_trial(
    trial_id: str,
    family: str,
    *,
    description: str,
    config: dict,
    dataset: str,
    result_ref: str = "",
    path: Path = DEFAULT_LOG,
) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown trial family {family!r}; pre-register it first")
    rec = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "trial_id": trial_id,
        "family": family,
        "description": description,
        "config": config,
        "dataset": dataset,
        "result_ref": result_ref,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {r["trial_id"] for r in read_trials(path)}
    if trial_id in existing:
        raise ValueError(f"trial_id {trial_id!r} already logged (log is append-only)")
    with path.open("a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def read_trials(path: Path = DEFAULT_LOG) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dsr_trial_count(path: Path = DEFAULT_LOG) -> int:
    """Number of logged OOS trials that count toward the deflated Sharpe (>= 1)."""
    return max(1, sum(1 for r in read_trials(path) if r["family"] in DSR_FAMILIES))
