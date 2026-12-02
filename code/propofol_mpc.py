"""Closed-loop propofol infusion guided by the Bispectral Index (BIS).

Patient model
-------------
Pharmacokinetics: the three-compartment model of Schnider et al. (1998),
with the effect-site rate constant k_e0 = 0.456 /min of Schnider et al. (1999).
Pharmacodynamics: the propofol-only part of the BIS model of Bouillon et al.
(2004): BIS = E0 (1 - Ce^g / (Ce^g + C50^g)), E0 = 97.4, C50 = 4.47 ug/mL,
g = 1.43.

A virtual patient multiplies the typical values for their age, weight, height
and sex by log-normal factors. The coefficients of variation are those
reported by Schuttler and Ihmsen (2000) for the PK and by Bouillon et al.
(2004) for C50 and g; the 40% for k_e0 is an assumption. The surgical
stimulation profile is the one of Struys et al. (2004), as implemented in the
Python Anesthesia Simulator (Aubouin-Pairault et al., 2023).

Controller
----------
The controller knows the patient's covariates and uses the typical (population)
model. Because the BIS is a decreasing function of the effect-site
concentration, a BIS target is a concentration target, and with a linear PK
model the receding-horizon problem is a quadratic program whose parameters are
the predicted state, the concentration target and the concentration ceiling.
With feedback, the controller estimates an output offset w from the measured
BIS and moves its concentration target accordingly; without feedback it is
effect-site target-controlled infusion on the population model.

Units: time in minutes, amounts in mg, volumes in L, concentrations in
ug/mL (= mg/L), infusion rates in mg/min.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import cvxpy as cp
from scipy.linalg import expm

DT = 10 / 60            # control and measurement period, min (10 s)
T_END = 60.0            # length of a case, min
BIS_TARGET = 50.0
BIS_LOW, BIS_HIGH = 40.0, 60.0
U_MAX = 200.0           # mg/min: 1200 mL/h of 1% (10 mg/mL) propofol
E0, C50, GAMMA = 97.4, 4.47, 1.43   # Bouillon et al. (2004), propofol alone
KE0 = 0.456                          # Schnider et al. (1999), 1/min
CE_CAP = 8.0            # ug/mL: ceiling on the predicted effect-site concentration (design choice)

# Coefficients of variation used to draw virtual patients.
CV_PK = {"v1": 0.400, "v2": 0.548, "v3": 0.469,
         "cl1": 0.374, "cl2": 0.519, "cl3": 0.509}  # Schuttler and Ihmsen (2000)
CV_KE0 = 0.40                                         # assumption
CV_C50, CV_GAMMA = 0.182, 0.304                      # Bouillon et al. (2004)

# Struys et al. (2004) stimulation profile: (minute, BIS offset).
STIMULUS = np.array([
    [0, 0], [9.9, 0], [10, 20], [12, 20], [13, 0], [19.9, 0], [20.2, 20], [21, 20],
    [21.5, 0], [26, -20], [27, 20], [28, 10], [36, 10], [37, 30], [37.5, 30], [38, 10],
    [41, 10], [41.5, 30], [42, 30], [43, 10], [47, 10], [47.5, 30], [50, 30], [51, 10],
    [56, 10], [56.5, 0], [60, 0]])


def stimulus(t):
    return np.interp(t, STIMULUS[:, 0], STIMULUS[:, 1])


def lean_body_mass(weight, height, male):
    """James formula, as used by Schnider et al. (1998)."""
    if male:
        return 1.1 * weight - 128 * (weight / height) ** 2
    return 1.07 * weight - 148 * (weight / height) ** 2


def schnider(age, weight, height, male):
    """Typical Schnider volumes (L) and clearances (L/min)."""
    lbm = lean_body_mass(weight, height, male)
    return {
        "v1": 4.27, "v2": 18.9 - 0.391 * (age - 53), "v3": 238.0,
        "cl1": 1.89 + 0.0456 * (weight - 77) - 0.0681 * (lbm - 59) + 0.0264 * (height - 177),
        "cl2": 1.29 - 0.024 * (age - 53), "cl3": 0.836,
    }


@dataclass
class Patient:
    age: float
    weight: float
    height: float
    male: bool
    pk: dict
    ke0: float = KE0
    c50: float = C50
    gamma: float = GAMMA
    e0: float = E0
    label: str = ""

    def matrices(self, dt=DT):
        """Exact zero-order-hold discretization of x = (A1, A2, A3, Ce)."""
        p = self.pk
        k10, k12, k13 = p["cl1"] / p["v1"], p["cl2"] / p["v1"], p["cl3"] / p["v1"]
        k21, k31 = p["cl2"] / p["v2"], p["cl3"] / p["v3"]
        Ac = np.array([
            [-(k10 + k12 + k13), k21, k31, 0.0],
            [k12, -k21, 0.0, 0.0],
            [k13, 0.0, -k31, 0.0],
            [self.ke0 / p["v1"], 0.0, 0.0, -self.ke0],
        ])
        Bc = np.array([1.0, 0.0, 0.0, 0.0])
        M = np.zeros((5, 5))
        M[:4, :4], M[:4, 4] = Ac, Bc
        E = expm(M * dt)
        return E[:4, :4], E[:4, 4]

    def bis(self, ce):
        ce = np.maximum(ce, 0.0)
        return self.e0 * (1 - ce ** self.gamma / (ce ** self.gamma + self.c50 ** self.gamma))

    def ce_for_bis(self, bis):
        bis = np.clip(bis, 1.0, self.e0 - 0.5)
        return self.c50 * ((self.e0 - bis) / bis) ** (1 / self.gamma)


def nominal(age, weight, height, male, label=""):
    return Patient(age, weight, height, male, schnider(age, weight, height, male), label=label)


def cohort(n=16, seed=6162):
    """Pairs (virtual patient, population model for the same covariates)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n):
        male = bool(i % 2 == 0)
        age = float(np.round(rng.uniform(20, 80)))
        height = float(np.round(rng.normal(176 if male else 163, 7)))
        bmi = rng.uniform(20, 30)
        weight = float(np.round(bmi * (height / 100) ** 2))
        nom = nominal(age, weight, height, male)
        lognormal = lambda cv: np.exp(rng.normal(0, np.sqrt(np.log1p(cv ** 2))))
        pk = {k: v * lognormal(CV_PK[k]) for k, v in nom.pk.items()}
        true = Patient(age, weight, height, male, pk, ke0=KE0 * lognormal(CV_KE0),
                       c50=C50 * lognormal(CV_C50), gamma=GAMMA * lognormal(CV_GAMMA))
        tag = f"{'M' if male else 'F'}, {age:.0f} y, {weight:.0f} kg"
        true.label = nom.label = tag
        pairs.append((true, nom))
    return pairs


class MPC:
    """Receding-horizon infusion as a parametric QP in the inputs.

    Horizon: 60 steps (10 min), with the infusion held for 3 steps (30 s) per
    decision, so 20 decisions. Parameters: predicted state x, concentration
    target c_ref and concentration ceiling c_max, the lower of the concentration
    at the BIS floor and CE_CAP, imposed as a soft constraint.
    """

    def __init__(self, model: Patient, horizon=60, block=3, rho=1e-4, slack_weight=1e3):
        A, b = model.matrices()
        self.model, self.A, self.b = model, A, b
        n_moves = horizon // block
        F = np.zeros((horizon, 4))          # Ce_k = F_k x + G_k u
        G = np.zeros((horizon, n_moves))
        Ak, cols = np.eye(4), np.zeros((4, n_moves))
        for k in range(horizon):
            cols = A @ cols
            cols[:, k // block] += b
            Ak = A @ Ak
            F[k], G[k] = Ak[3], cols[3]
        self.F, self.G = F, G
        self.x = cp.Parameter(4)
        self.c_ref = cp.Parameter()
        self.c_max = cp.Parameter()
        self.u = cp.Variable(n_moves)
        s = cp.Variable(horizon, nonneg=True)
        ce = F @ self.x + G @ self.u
        cost = (cp.sum_squares(ce - self.c_ref) + rho * cp.sum_squares(self.u)
                + slack_weight * cp.sum_squares(s))
        cons = [self.u >= 0, self.u <= U_MAX, ce <= self.c_max + s]
        self.problem = cp.Problem(cp.Minimize(cost), cons)

    def __call__(self, x, bis_target_eff, bis_floor_eff):
        self.x.value = x
        self.c_ref.value = float(self.model.ce_for_bis(bis_target_eff))
        self.c_max.value = min(float(self.model.ce_for_bis(bis_floor_eff)), CE_CAP)
        self.problem.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-6, eps_rel=1e-6,
                           max_iter=20000)
        return float(np.clip(self.u.value[0], 0, U_MAX))

    def plan(self):
        """The last solution: predicted Ce over the horizon and the planned moves."""
        ce = self.F @ self.x.value + self.G @ self.u.value
        return ce, np.clip(self.u.value, 0, U_MAX)


@dataclass
class Run:
    t: np.ndarray
    bis: np.ndarray          # measured BIS
    bis_true: np.ndarray     # noise-free BIS, stimulation included
    u: np.ndarray            # mg/min
    ce: np.ndarray           # true effect-site concentration
    cp: np.ndarray           # true plasma concentration
    ce_model: np.ndarray     # controller's predicted effect-site concentration
    w_hat: np.ndarray        # estimated BIS offset
    amounts: np.ndarray      # true drug amounts (mg) in the three compartments
    plans: list = field(default_factory=list)   # (step, predicted Ce, planned moves, w_hat)
    meta: dict = field(default_factory=dict)


def simulate(true: Patient, model: Patient, feedback=True, noise_seed=0, tau_w=1.0,
             mpc: MPC | None = None, disturbances=True, record_every=0):
    """One 60-minute case. tau_w: time constant (min) of the offset estimator.
    record_every > 0 keeps the controller's plan every that many steps."""
    mpc = mpc or MPC(model)
    A_true, b_true = true.matrices()
    n = int(round(T_END / DT))
    rng = np.random.default_rng(noise_seed)
    # BIS noise: first-order autoregressive, standard deviation 3,
    # correlation time 20 s.
    phi = np.exp(-DT / (20 / 60))
    eps = 3.0 * rng.normal(size=n + 1)
    noise = np.zeros(n + 1)
    for k in range(1, n + 1):
        noise[k] = phi * noise[k - 1] + np.sqrt(1 - phi ** 2) * eps[k]

    x, xm, w_hat = np.zeros(4), np.zeros(4), 0.0
    alpha = DT / (tau_w + DT)
    out = {k: np.zeros(n + 1) for k in ("bis", "bis_true", "ce", "cp", "ce_model", "w_hat")}
    u_log = np.zeros(n)
    amounts = np.zeros((n + 1, 3))
    plans = []
    for k in range(n + 1):
        t = k * DT
        w = stimulus(t) if disturbances else 0.0
        y_true = true.bis(x[3]) + w
        y = float(np.clip(y_true + noise[k], 0, 100))
        if feedback:
            # Offset between measured BIS and the controller's own prediction.
            w_hat += alpha * (y - model.bis(xm[3]) - w_hat)
        out["bis"][k], out["bis_true"][k] = y, y_true
        out["ce"][k], out["cp"][k] = x[3], x[0] / true.pk["v1"]
        out["ce_model"][k], out["w_hat"][k] = xm[3], w_hat
        amounts[k] = x[:3]
        if k == n:
            break
        u = mpc(xm, BIS_TARGET - w_hat, BIS_LOW - w_hat)
        u_log[k] = u
        if record_every and k % record_every == 0:
            ce_plan, u_plan = mpc.plan()
            plans.append((k, ce_plan, u_plan, w_hat))
        x = A_true @ x + b_true * u
        xm = mpc.A @ xm + mpc.b * u
    return Run(t=np.arange(n + 1) * DT, u=u_log, amounts=amounts, plans=plans, **out,
               meta={"label": true.label, "weight": true.weight, "feedback": feedback})


def metrics(run: Run, maintenance_start=5.0):
    """Varvel et al. (1992) style performance numbers on the noise-free BIS."""
    t, b = run.t, run.bis_true
    below60 = np.nonzero(b <= BIS_HIGH)[0]
    t_ind = float(t[below60[0]]) if below60.size else np.nan
    m = t >= maintenance_start
    pe = 100 * (b[m] - BIS_TARGET) / BIS_TARGET
    return {
        "induction_min": t_ind,
        "mdpe": float(np.median(pe)),
        "mdape": float(np.median(np.abs(pe))),
        "in_band": float(np.mean((b[m] >= BIS_LOW) & (b[m] <= BIS_HIGH))),
        "below_40": float(np.mean(b[m] < BIS_LOW)),
        "min_bis": float(b[m].min()),
        "dose_mg_per_kg": float(run.u.sum() * DT / run.meta["weight"]),
    }


def experiment(n=16, seed=6162, record_every=0):
    pairs = cohort(n, seed)
    runs = {"feedback": [], "open_loop": []}
    for i, (true, nom) in enumerate(pairs):
        mpc = MPC(nom)
        for name in runs:
            runs[name].append(simulate(true, nom, feedback=name == "feedback", noise_seed=i,
                                       mpc=mpc, record_every=record_every))
    return pairs, runs


def summary_table(runs):
    """Median and range over the cohort of each metric, per controller."""
    rows = {}
    for name, rs in runs.items():
        M = [metrics(r) for r in rs]
        rows[name] = {k: (float(np.median([m[k] for m in M])),
                          float(np.min([m[k] for m in M])),
                          float(np.max([m[k] for m in M]))) for k in M[0]}
    return rows


def cohort_figure(runs):
    """BIS, infusion and effect-site concentration of the whole cohort, two controllers."""
    import matplotlib.pyplot as plt
    from book_figure_theme import INK, MUTED, PALETTE, RULE, SOFT, TEXT_WIDTH, label

    names = [("open_loop", "Population model, no BIS feedback", PALETTE["vermilion"]),
             ("feedback", "MPC with BIS feedback", PALETTE["blue"])]
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_WIDTH, 6.4), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [0.55, 2.0, 1.2, 1.2], "hspace": 0.28,
                                          "wspace": 0.08})
    t = runs["feedback"][0].t
    for j, (name, title, color) in enumerate(names):
        rs = runs[name]
        ax = axes[0, j]
        ax.fill_between(t, 0, stimulus(t), step=None, color=MUTED, alpha=0.35, lw=0)
        ax.axhline(0, color=RULE, lw=0.6)
        ax.set_title(title, color=color, fontsize=9.5)
        ax.set_yticks([-20, 0, 30])
        ax = axes[1, j]
        ax.axhspan(BIS_LOW, BIS_HIGH, color=SOFT, lw=0)
        ax.axhline(BIS_TARGET, color=MUTED, lw=0.6, ls=(0, (4, 3)))
        B = np.array([r.bis_true for r in rs])
        for b in B:
            ax.plot(t, b, color=color, lw=0.55, alpha=0.35)
        ax.plot(t, np.median(B, axis=0), color=color, lw=1.6)
        ax.set_ylim(15, 100)
        ax = axes[2, j]
        U = np.array([60 * r.u / r.meta["weight"] for r in rs])     # mg/kg/h
        lo, med, hi = np.percentile(U, [10, 50, 90], axis=0)
        ax.fill_between(t[:-1], lo, hi, step="post", color=color, alpha=0.18, lw=0)
        ax.step(t[:-1], med, where="post", color=color, lw=1.1)
        ax.set_ylim(0, 60)
        peak = np.median(U[:, 0])
        ax.annotate(f"induction: {peak:.0f}", xy=(0.4, 58), xytext=(4, 50), fontsize=7.5,
                    color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
        ax = axes[3, j]
        for r in rs:
            ax.plot(t, r.ce, color=color, lw=0.55, alpha=0.45)
        ax.axhline(CE_CAP, color=MUTED, lw=0.6, ls=(0, (4, 3)))
        ax.set_ylim(0, 10)
        ax.set_xlabel("time (min)")
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    axes[0, 0].set_ylabel("stimulus\n(BIS)", fontsize=8.5)
    axes[1, 0].set_ylabel("BIS")
    axes[2, 0].set_ylabel("infusion\n(mg/kg/h)")
    axes[3, 0].set_ylabel("$C_e$ ($\\mu$g/mL)")
    label(axes[1, 1], 62.0, BIS_TARGET, "target", color=MUTED, fontsize=7.5)
    label(axes[3, 1], 62.0, CE_CAP, "cap", color=MUTED, fontsize=7.5)
    fig.align_ylabels(axes[:, 0])
    return fig
