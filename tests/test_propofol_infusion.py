"""Checks for the propofol infusion model, its replay data, and chapter wiring."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from propofol_mpc import (C50, DT, E0, GAMMA, KE0, MPC, U_MAX, cohort, nominal,  # noqa: E402
                          schnider, simulate)

DATA = ROOT / "interactive" / "propofol-infusion-data.json"


def test_schnider_typical_values():
    # Schnider et al. (1998) center covariates on 53 years, 77 kg, 177 cm and LBM 59 kg;
    # the James formula gives 60.5 kg for this man, so CL1 is slightly below 1.89.
    p = schnider(53, 77, 177, True)
    assert p["v1"] == 4.27 and p["v3"] == 238.0 and p["cl3"] == 0.836
    assert p["v2"] == pytest.approx(18.9) and p["cl2"] == pytest.approx(1.29)
    assert p["cl1"] == pytest.approx(1.89 - 0.0681 * 1.476, abs=1e-3)


def test_bis_map_is_decreasing_and_inverted():
    pt = nominal(40, 70, 175, True)
    c = np.linspace(0.1, 12, 50)
    assert np.all(np.diff(pt.bis(c)) < 0)
    assert pt.bis(0.0) == pytest.approx(E0)
    assert pt.bis(C50) == pytest.approx(E0 / 2)
    for b in (40.0, 50.0, 60.0):
        assert pt.bis(pt.ce_for_bis(b)) == pytest.approx(b)


def test_discretization_conserves_mass_without_elimination():
    pt = nominal(40, 70, 175, True)
    pt.pk = dict(pt.pk, cl1=0.0)
    A, b = pt.matrices()
    x = np.zeros(4)
    for _ in range(30):
        x = A @ x + b * 6.0
    assert x[:3].sum() == pytest.approx(30 * DT * 6.0, rel=1e-9)


def test_feedback_removes_bias_on_a_mismatched_patient():
    true, nom = cohort(16)[7]
    mpc = MPC(nom)
    fb = simulate(true, nom, feedback=True, mpc=mpc, disturbances=False)
    ol = simulate(true, nom, feedback=False, mpc=mpc, disturbances=False)
    late = fb.t > 20
    assert abs(np.mean(fb.bis_true[late]) - 50) < 3
    assert abs(np.mean(ol.bis_true[late]) - 50) > 10
    assert np.all(fb.u >= 0) and np.all(fb.u <= U_MAX + 1e-9)


def test_replay_data_matches_the_model():
    data = json.loads(DATA.read_text())
    assert len(data["patients"]) == 16
    pairs = cohort(16)
    for p, (true, nom) in zip(data["patients"], pairs):
        assert p["true"]["c50"] == pytest.approx(true.c50, abs=0.01)
        assert p["model"]["ke0"] == pytest.approx(KE0)
        assert p["model"]["gamma"] == pytest.approx(GAMMA)
        for run in p["runs"].values():
            assert len(run["bis"]) == len(run["ce"]) == len(run["u"]) + 1
            assert len(run["plans"]) > 50
    fb, ol = data["summary"]["feedback"], data["summary"]["open_loop"]
    assert fb["mdape"][0] < ol["mdape"][0]


def test_chapter_embeds_replay_and_figure():
    for chapter in ("parametric-controllers.md", "fr/parametric-controllers.md"):
        text = (ROOT / chapter).read_text()
        assert "../interactive/propofol-infusion.html" in text
        assert ":placeholder: _static/propofol_infusion/cohort.svg" in text
        assert ":class: propofol-infusion-replay" in text
        assert "from propofol_mpc import" in text
    for suffix in ("svg", "pdf", "png"):
        assert (ROOT / "_static" / "propofol_infusion" / f"cohort.{suffix}").exists()
    css = (ROOT / "_static" / "custom.css").read_text()
    assert ".propofol-infusion-replay > div > div" in css
