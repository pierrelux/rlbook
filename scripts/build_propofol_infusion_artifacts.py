#!/usr/bin/env python3
"""Rebuild the propofol infusion cohort figure and the replay data.

Run from the repository root: uv run python scripts/build_propofol_infusion_artifacts.py
Writes _static/propofol_infusion/cohort.{svg,pdf,png} (the placeholder of the
replay) and interactive/propofol-infusion-data.json (read by
interactive/propofol-infusion.html).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from book_figure_theme import apply_style, save  # noqa: E402
from propofol_mpc import (BIS_HIGH, BIS_LOW, BIS_TARGET, CE_CAP, DT, STIMULUS, U_MAX,  # noqa: E402
                          cohort_figure, experiment, metrics, summary_table)

STATIC = ROOT / "_static" / "propofol_infusion"
DATA = ROOT / "interactive" / "propofol-infusion-data.json"
PLAN_EVERY = 6          # keep the controller's plan once a minute


def r(values, digits):
    return [round(float(v), digits) for v in np.asarray(values).ravel()]


def run_record(run, true, nom):
    w = run.meta["weight"]
    plans = []
    for k, ce_plan, u_plan, w_hat in run.plans:
        ce_pts = ce_plan[2::3]                       # end of each 30 s move
        plans.append({
            "k": int(k),
            "ce": r(ce_pts, 2),
            "bis": r(nom.bis(ce_pts) + w_hat, 1),
            "u": r(60 * u_plan / w, 1),
        })
    return {
        "bis": r(run.bis, 1), "bis_true": r(run.bis_true, 1),
        "u": r(60 * run.u / w, 1),
        "ce": r(run.ce, 2), "cp": r(run.cp, 2), "ce_model": r(run.ce_model, 2),
        "c2": r(run.amounts[:, 1] / true.pk["v2"], 2),
        "c3": r(run.amounts[:, 2] / true.pk["v3"], 2),
        "w_hat": r(run.w_hat, 1),
        "plans": plans,
        "metrics": {k: round(v, 3) for k, v in metrics(run).items()},
    }


def main():
    pairs, runs = experiment(record_every=PLAN_EVERY)
    apply_style("propofol-infusion")
    save(cohort_figure(runs), STATIC, "cohort")

    patients = []
    for i, (true, nom) in enumerate(pairs):
        patients.append({
            "label": true.label, "age": true.age, "weight": true.weight,
            "height": true.height, "male": true.male,
            "true": {"ke0": round(true.ke0, 3), "c50": round(true.c50, 2),
                     "gamma": round(true.gamma, 2),
                     **{k: round(v, 3) for k, v in true.pk.items()}},
            "model": {"ke0": round(nom.ke0, 3), "c50": round(nom.c50, 2),
                      "gamma": round(nom.gamma, 2),
                      **{k: round(v, 3) for k, v in nom.pk.items()}},
            "runs": {name: run_record(runs[name][i], true, nom) for name in runs},
        })
    data = {
        "dt_min": DT, "plan_every": PLAN_EVERY, "plan_step_min": 3 * DT,
        "bis_target": BIS_TARGET, "bis_band": [BIS_LOW, BIS_HIGH], "ce_cap": CE_CAP,
        "u_max_mg_per_min": U_MAX,
        "stimulus": STIMULUS.tolist(),
        "summary": summary_table(runs),
        "patients": patients,
    }
    DATA.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {DATA.relative_to(ROOT)} ({DATA.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
