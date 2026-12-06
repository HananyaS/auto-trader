"""End-to-end orchestrator on a tiny synthetic market: report shape, ledger, holdout seal."""

from __future__ import annotations

import json

import pytest

from intraday.gbm import GRID
from intraday.run_poc import RunConfig, run
from intraday.synth import SyntheticMarket
from intraday.trial_log import read_trials


def test_run_poc_end_to_end(tmp_path):
    ds = SyntheticMarket("2024-01-02", "2024-05-31", n_symbols=8, p_in_play=0.15, seed=2)
    cfg = RunConfig(out_dir=tmp_path, holdout_days=10, grid=GRID[:1], n_boot=60, n_perm=10,
                    fill_check_trades=20, run_id="t")
    rep = run(ds, cfg)
    assert rep["verdict"] == "POWER_NOT_MET"  # pre-check power 0.05 < 0.70
    assert set(rep["family_mean_r"]) == {
        "s0.75_t30", "s0.75_t60", "s0.75_t120", "s1_t30", "s1_t60", "s1_t120",
        "s1.5_t30", "s1.5_t60", "s1.5_t120"}
    assert 0.0 <= rep["inputs"]["pbo"] <= 1.0
    assert rep["fill_path_check"]["n"] > 0
    fams = {r["family"] for r in read_trials(tmp_path / "trials.jsonl")}
    assert {"gbm_walkforward", "model_free_sorts", "benchmarks", "label_configs"} <= fams
    assert rep["dsr_trials"] == len(read_trials(tmp_path / "trials.jsonl"))
    seal = json.loads((tmp_path / "holdout_seal.json").read_text())
    assert seal["n_days"] == 10 and len(seal["opened"]) == 1
    with pytest.raises(RuntimeError, match="already opened"):
        run(ds, RunConfig(out_dir=tmp_path, holdout_days=10, grid=GRID[:1], n_boot=60,
                          n_perm=10, run_id="t2"))
