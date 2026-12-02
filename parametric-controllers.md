---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---
# Parametric and Approximate Controllers

Real-time model predictive control places strict limits on computation. In applications such as adaptive optics, the controller must run at kilohertz rates. A sampling frequency of 1000 Hz allows only one millisecond per step to compute and apply a control input. This makes efficiency a first-class concern.

The structure of MPC lends itself naturally to optimization reuse. Each time step requires solving a problem with the same dynamics and constraints. Only the initial state, forecasts, or reference signals change. Instead of treating each instance as a new problem, we can frame MPC as a *parametric optimization problem* and focus on how the solution evolves with the parameter.

Can the previous solution, its local sensitivity, or a learned approximation
replace part of the next online optimization without hiding when that
approximation ceases to be valid?

## General Framework: Parametric Optimization

How do the optimizer and optimal value change as the initial state, forecast,
or reference parameter moves?

We begin with a general optimization problem indexed by a parameter $\boldsymbol{\theta} \in \Theta \subset \mathbb{R}^p$:

$$
\begin{aligned}
\min_{\mathbf{x} \in \mathbb{R}^n} \quad & f(\mathbf{x}; \boldsymbol{\theta}) \\
\text{s.t.} \quad & \mathbf{g}(\mathbf{x}; \boldsymbol{\theta}) \le \mathbf{0}, \\
& \mathbf{h}(\mathbf{x}; \boldsymbol{\theta}) = \mathbf{0}.
\end{aligned}
$$

For each value of $\boldsymbol{\theta}$, we obtain a concrete optimization problem. The goal is to understand how the optimizer $\mathbf{x}^\star(\boldsymbol{\theta})$ and value function

$$
v(\boldsymbol{\theta}) := \inf\{\, f(\mathbf{x}; \boldsymbol{\theta}) : \mathbf{x} \text{ feasible at } \boldsymbol{\theta}\,\}
$$

depend on $\boldsymbol{\theta}$.

When the problem is smooth and regular, the Karush–Kuhn–Tucker (KKT) conditions characterize optimality:

$$
\begin{aligned}
\nabla_{\mathbf{x}} f(\mathbf{x}; \boldsymbol{\theta})
+ \nabla_{\mathbf{x}} \mathbf{g}(\mathbf{x}; \boldsymbol{\theta})^\top \boldsymbol{\lambda}
+ \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}; \boldsymbol{\theta})^\top \boldsymbol{\nu} &= 0, \\
\mathbf{g}(\mathbf{x}; \boldsymbol{\theta}) \le 0, \quad
\boldsymbol{\lambda} \ge 0, \quad
\lambda_i g_i(\mathbf{x}; \boldsymbol{\theta}) &= 0, \\
\mathbf{h}(\mathbf{x}; \boldsymbol{\theta}) &= 0.
\end{aligned}
$$

If the active set remains fixed over changes in $\boldsymbol{\theta}$, the implicit function theorem ensures that the mappings

$$
\boldsymbol{\theta} \mapsto \mathbf{x}^\star(\boldsymbol{\theta}), \quad
\boldsymbol{\theta} \mapsto \boldsymbol{\lambda}^\star(\boldsymbol{\theta}), \quad
\boldsymbol{\theta} \mapsto \boldsymbol{\nu}^\star(\boldsymbol{\theta})
$$

are differentiable.

In linear and quadratic programming, this structure becomes even more tractable. Consider a linear program with affine dependence on $\boldsymbol{\theta}$:

$$
\min_{\mathbf{x}} \ \mathbf{c}(\boldsymbol{\theta})^\top \mathbf{x}
\quad \text{s.t.} \quad \mathbf{A}(\boldsymbol{\theta})\mathbf{x} \le \mathbf{b}(\boldsymbol{\theta}).
$$

Each active set determines a basis and thus a region in $\Theta$ where the solution is affine in $\boldsymbol{\theta}$. The feasible parameter space is partitioned into polyhedral regions, each with its own affine law.

Similarly, in strictly convex quadratic programs

$$
\min_{\mathbf{x}} \ \tfrac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x} + \mathbf{q}(\boldsymbol{\theta})^\top \mathbf{x}
\quad \text{s.t.} \quad \mathbf{A}\mathbf{x} \le \mathbf{b}(\boldsymbol{\theta}), \qquad \mathbf{H} \succ 0,
$$

each active set again leads to an affine optimizer, with piecewise-affine global structure and a piecewise-quadratic value function.

Parametric programming focuses on the structure of the map $\boldsymbol{\theta} \mapsto \mathbf{x}^\star(\boldsymbol{\theta})$, and the regions over which this map takes a simple form.

### Solution Sensitivity via the Implicit Function Theorem 

We often meet equations of the form

$$
F(y,\boldsymbol{\theta})=0,
$$

where $y\in\mathbb{R}^m$ are unknowns and $\boldsymbol{\theta}\in\mathbb{R}^p$ are parameters. The **implicit function theorem** says that, if $F$ is smooth and the Jacobian with respect to $y$,

$$
\frac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star),
$$

is invertible at a solution $(y^\star,\boldsymbol{\theta}^\star)$, then in a neighborhood of $\boldsymbol{\theta}^\star$ there exists a unique smooth mapping $y(\boldsymbol{\theta})$ with $F(y(\boldsymbol{\theta}),\boldsymbol{\theta})=0$ and $y(\boldsymbol{\theta}^\star)=y^\star$. Moreover, its derivative is

$$
\frac{d y}{d\boldsymbol{\theta}}(\boldsymbol{\theta}^\star)
\;=\;
-\Big(\tfrac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star)\Big)^{-1}
\;\tfrac{\partial F}{\partial \boldsymbol{\theta}}(y^\star,\boldsymbol{\theta}^\star).
$$

In words: if the square Jacobian in $y$ is nonsingular, the solution varies smoothly with the parameter, and we can differentiate it by solving one linear system.

Return to $(P_{\theta})$ and its KKT system. Collect the primal and dual variables into

$$
y \;:=\; (\mathbf{x},\,\boldsymbol{\lambda},\,\boldsymbol{\nu}),
$$

and write the KKT equations as a single residual

$$
F(y,\boldsymbol{\theta}) \;=\; 
\begin{bmatrix}
\nabla_{\mathbf{x}} f(\mathbf{x};\boldsymbol{\theta})
+ \nabla_{\mathbf{x}} \mathbf{g}(\mathbf{x};\boldsymbol{\theta})^\top \boldsymbol{\lambda}
+ \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x};\boldsymbol{\theta})^\top \boldsymbol{\nu} \\
\mathbf{h}(\mathbf{x};\boldsymbol{\theta}) \\
\mathbf{g}_\mathcal{A}(\mathbf{x};\boldsymbol{\theta})
\end{bmatrix}
\;=\; \mathbf{0}.
$$

Here $\mathcal{A}$ denotes the set of inequality constraints active at the solution (the complementarity part is encoded by keeping $\mathcal{A}$ fixed; see below).

To invoke IFT, we need the Jacobian $\partial F/\partial y$ to be invertible at $(y^\star,\boldsymbol{\theta}^\star)$. Standard regularity conditions that ensure this are:

* **LICQ (Linear Independence Constraint Qualification)** at $(\mathbf{x}^\star,\boldsymbol{\theta}^\star)$: the gradients of all active constraints are linearly independent.
* **Second-order sufficiency** on the critical cone (the Lagrangian Hessian is positive definite on feasible directions).
* **Strict complementarity** (optional but convenient): each active inequality has a strictly positive multiplier.

Under these, the **KKT matrix**,

$$
K \;=\;
\frac{\partial F}{\partial y}(y^\star,\boldsymbol{\theta}^\star)
\;=\;
\begin{bmatrix}
\nabla^2_{\mathbf{x}\mathbf{x}} \mathcal{L}(\mathbf{x}^\star,\boldsymbol{\lambda}^\star,\boldsymbol{\nu}^\star;\boldsymbol{\theta}^\star)
& \nabla_{\mathbf{x}} \mathbf{g}_\mathcal{A}(\mathbf{x}^\star;\boldsymbol{\theta}^\star)^\top
& \nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}^\star;\boldsymbol{\theta}^\star)^\top \\
\nabla_{\mathbf{x}} \mathbf{g}_\mathcal{A}(\mathbf{x}^\star;\boldsymbol{\theta}^\star) & 0 & 0 \\
\nabla_{\mathbf{x}} \mathbf{h}(\mathbf{x}^\star;\boldsymbol{\theta}^\star) & 0 & 0
\end{bmatrix},
$$

is nonsingular. Here $\mathcal{L}=f+\boldsymbol{\lambda}^\top \mathbf{g}+\boldsymbol{\nu}^\top \mathbf{h}$.

The right-hand side sensitivity to parameters is

$$
G \;=\; \frac{\partial F}{\partial \boldsymbol{\theta}}(y^\star,\boldsymbol{\theta}^\star)
\;=\;
\begin{bmatrix}
\nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} f
+ \sum_{i\in\mathcal{A}} \lambda_i^\star \nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} g_i
+ \sum_j \nu_j^\star \nabla_{\boldsymbol{\theta}}\nabla_{\mathbf{x}} h_j \\
\nabla_{\boldsymbol{\theta}} \mathbf{h} \\
\nabla_{\boldsymbol{\theta}} \mathbf{g}_\mathcal{A}
\end{bmatrix}_{(\mathbf{x}^\star,\boldsymbol{\theta}^\star)} .
$$

IFT then gives **local differentiability of the optimizer and multipliers**:

$$
\frac{d y^\star}{d\boldsymbol{\theta}}(\boldsymbol{\theta}^\star)
\;=\; -\,K^{-1} G.
$$

The formula above is valid **as long as the active set $\mathcal{A}$ does not change**. If a constraint switches between active/inactive, the mapping remains piecewise smooth, but the derivative may jump. In MPC, this is exactly why warm-starts are very effective most of the time and occasionally require a refactorization when the active set flips.

In parametric MPC, $\boldsymbol{\theta}$ gathers the current state, references, and forecasts. The IFT tells us that, under regularity and a stable active set, the optimal trajectory and first input vary smoothly with $\boldsymbol{\theta}$. The linear map $-K^{-1}G$ is exactly the object used in sensitivity-based warm starts and real-time iterations: small changes in $\boldsymbol{\theta}$ can be propagated through a single KKT solve to update the primal–dual guess before taking one or two Newton/SQP steps.

### Predictor-Corrector MPC

We start with a smooth root-finding problem

$$
F(y)=0,\qquad F:\mathbb{R}^m\to\mathbb{R}^m.
$$

**Newton's method** iterates

$$
y^{(t+1)} \;=\; y^{(t)} - \big[\nabla F(y^{(t)})\big]^{-1} F\big(y^{(t)}\big),
$$

or equivalently solves the linearized system

$$
\nabla F(y^{(t)})\,\Delta y^{(t)} = -F\big(y^{(t)}\big),\qquad y^{(t+1)}=y^{(t)}+\Delta y^{(t)}.
$$

Convergence is local and fast when the Jacobian is nonsingular and the initial guess is close.

Now suppose the root depends on a parameter:

$$
F\big(y,\theta\big)=0,\qquad \theta\in\mathbb{R}.
$$

We want the solution path $\theta\mapsto y^\star(\theta)$. **Numerical continuation** advances $\theta$ in small steps and uses the previous solution as a warm start for the next Newton solve. This is the simplest and most effective way to "track" solutions of parametric systems.

At a known solution $(y^\star,\theta^\star)$, differentiate $F(y^\star(\theta),\theta)=0$ with respect to $\theta$:

$$
\nabla_y F(y^\star,\theta^\star)\,\frac{dy^\star}{d\theta}(\theta^\star) \;+\; \nabla_\theta F(y^\star,\theta^\star) \;=\; 0.
$$

If $\nabla_y F$ is invertible (IFT conditions), the **tangent** is

$$
\frac{dy^\star}{d\theta}(\theta^\star) \;=\; -\big[\nabla_y F(y^\star,\theta^\star)\big]^{-1}\,\nabla_\theta F(y^\star,\theta^\star).
$$

This is exactly the **implicit differentiation** formula. Continuation uses it as a **predictor**:

$$
y_{\text{pred}} \;=\; y^\star(\theta^\star) \;+\; \Delta\theta\;\frac{dy^\star}{d\theta}(\theta^\star).
$$

Then a few **corrector** steps apply Newton to $F(\,\cdot\,,\theta^\star+\Delta\theta)=0$ starting from $y_{\text{pred}}$. If Newton converges quickly, the step $\Delta\theta$ was appropriate; otherwise reduce $\Delta\theta$ and retry.

For parametric KKT systems, set $y=(\mathbf{x},\boldsymbol{\lambda},\boldsymbol{\nu})$ where $\mathbf{x}$ stacks the primal decision variables (states and inputs), and $F(y,\theta)=0$ the KKT residual with $\theta$ collecting state, references, forecasts. The **KKT matrix** $K=\partial F/\partial y$ and **parameter sensitivity** $G=\partial F/\partial \theta$ give the tangent

$$
\frac{dy^\star}{d\theta} \;=\; -\,K^{-1}G.
$$

Continuation then becomes:

1. **Predictor**: $y_{\text{pred}} = y^\star + (\Delta\theta)\,(-K^{-1}G)$.
2. **Corrector**: a few Newton/SQP steps on the KKT equations at the new $\theta$.

In MPC, this yields efficient **warm starts** across time. As the parameter $\theta_t$ (current state and references) changes slightly, we predict the new primal-dual point and correct with 1–2 iterations, which is often enough to reach tolerance in real time.



## Amortized Optimization and Neural Approximation of Controllers

Can a trained function approximate the parametric optimizer closely enough to
replace most online solves?

The idea of reusing structure across similar optimization problems is not exclusive to parametric programming. In machine learning, a related concept known as **amortized optimization** aims to reduce the cost of repeated inference by replacing explicit optimization with a function that has been *learned* to approximate the solution map. This approach shifts the computational burden from online solving to offline training.

The goal is to construct a function $\hat{\pi}_{\phi}(\boldsymbol{\theta})$, typically parameterized by a neural network, that maps the input $\boldsymbol{\theta}$ to an approximate solution $\hat{z}^\star(\boldsymbol{\theta})$ or control action $\hat{\mathbf{u}}_0^\star(\boldsymbol{\theta})$. Once trained, this map can be evaluated quickly at runtime, with no need to solve an optimization problem explicitly.

Amortized optimization has emerged in several contexts:

* In **probabilistic inference**, where variational autoencoders (VAEs) amortize the computation of posterior distributions across a dataset.
* In **meta-learning**, where the objective is to learn a model that generalizes across tasks by internalizing how to adapt.
* In **hyperparameter optimization**, where learning a surrogate model can guide the search over configuration space efficiently.

This perspective has also begun to influence control. Recent work investigates how to **amortize nonlinear MPC (NMPC)** policies into neural networks. The training data come from solving many instances of the underlying optimal control problem offline. The resulting neural policy $\hat{\pi}_\phi$ acts as a differentiable, low-latency controller that can generalize to new situations within the training distribution.

Compared to explicit MPC, which partitions the parameter space and stores exact solutions region by region, amortized control smooths over the domain by learning an approximate policy globally. It is less precise, but scalable to high-dimensional problems where enumeration of regions is impossible.

Neural network amortization is advantageous due to the expressivity of these models. However, the challenge is ensuring **constraint satisfaction and safety**, which are hard to guarantee with unconstrained neural approximators. Hybrid approaches attempt to address this by combining a neural warm-start policy with a final projection step, or by embedding the network within a constrained optimization layer. Other strategies include learning structured architectures that respect known physics or control symmetries.


## Imitation Learning Framework

Which state distribution and supervised target make an approximate controller
match the optimizer where it will actually be deployed?
Consider a fixed horizon $N$ and parameter vector $\boldsymbol{\theta}$ encoding the current state, references, and forecasts. The oracle MPC controller solves

$$
\begin{aligned}
z^\star(\boldsymbol{\theta}) \in \arg\min_{z=(\mathbf{x}_{0:N},\mathbf{u}_{0:N-1})}
&\; J(z;\boldsymbol{\theta})\\
\text{s.t. }& \mathbf{x}_{k+1}=f(\mathbf{x}_k,\mathbf{u}_k;\boldsymbol{\theta}),\quad k=0..N-1,\\
& g(\mathbf{x}_k,\mathbf{u}_k;\boldsymbol{\theta})\le 0,\; h(\mathbf{x}_N;\boldsymbol{\theta})=0.
\end{aligned}
$$

The applied action is $\pi^\star(\boldsymbol{\theta}) := \mathbf{u}_0^\star(\boldsymbol{\theta})$. Our goal is to learn a fast surrogate mapping $\hat{\pi}_\phi:\boldsymbol{\theta}\mapsto \hat{\mathbf{u}}_0 \approx \pi^\star(\boldsymbol{\theta})$ that can be evaluated in microseconds, optionally followed by a safety projection layer.

**Supervised learning from oracle solutions.**
One first samples parameters $\boldsymbol{\theta}^{(i)}$ from the operational domain and solves the corresponding NMPC problems offline. The resulting dataset

$$
\mathcal{D} = \{ (\boldsymbol{\theta}^{(i)},\, \mathbf{u}_0^\star(\boldsymbol{\theta}^{(i)})) \}_{i=1}^M
$$

is then used to train a neural network $\hat{\pi}_\phi$ by minimizing

$$
\min_\phi \; \frac{1}{M}\sum_{i=1}^M \big\|\hat{\pi}_\phi(\boldsymbol{\theta}^{(i)}) - \mathbf{u}_0^\star(\boldsymbol{\theta}^{(i)})\big\|^2 .
$$

Once trained, the network acts as a surrogate for the optimizer, providing instantaneous evaluations that approximate the MPC law.


## Example: Propofol Infusion Control

How does a parametric receding-horizon controller translate a measured patient
state into a constrained infusion decision?

In total intravenous anesthesia, the hypnotic propofol is given by a syringe
pump, and the depth of anesthesia is monitored with the Bispectral Index
(BIS), a number computed from the electroencephalogram. It runs from about
$97$ in an awake patient to $0$ when cortical activity is suppressed, and
general anesthesia is usually kept between $40$ and $60$. Closing the loop
from BIS to the pump is an old problem in model predictive control; our
formulation follows {cite:t}`Sawaguchi2008`. The difficulty is not the
dynamics, which are linear apart from one static nonlinearity, but the
patient: two patients of the same age and weight can need concentrations that
differ by a factor of two, the effect lags the infusion by minutes, surgery
raises the BIS in bursts that the controller does not see coming, and drug
can be added but never withdrawn.

### Patient model

The drug amounts $a_1, a_2, a_3$ (mg) in a central compartment (blood and
well-perfused organs) and two peripheral compartments (muscle, then fat)
follow a three-compartment model, and an effect-site concentration $c_e$
(µg/mL) trails the plasma concentration $a_1/V_1$:

$$
\begin{aligned}
\dot a_1 &= -(k_{10} + k_{12} + k_{13})\,a_1 + k_{21}\,a_2 + k_{31}\,a_3 + u, \\
\dot a_2 &= k_{12}\,a_1 - k_{21}\,a_2, \\
\dot a_3 &= k_{13}\,a_1 - k_{31}\,a_3, \\
\dot c_e &= k_{e0}\,\bigl(a_1/V_1 - c_e\bigr),
\end{aligned}
$$

where $u$ is the infusion rate (mg/min), $k_{10} = CL_1/V_1$,
$k_{12} = CL_2/V_1$, $k_{21} = CL_2/V_2$, $k_{13} = CL_3/V_1$ and
$k_{31} = CL_3/V_3$. The volumes $V_i$ (L) and clearances $CL_i$ (L/min) are
those of {cite:t}`Schnider1998`, which depend on age, weight, height and lean
body mass, and $k_{e0} = 0.456\ \mathrm{min}^{-1}$ comes from
{cite:t}`Schnider1999`. The BIS is a decreasing sigmoid of $c_e$, plus an
offset $w(t)$ caused by surgical stimulation:

$$
\mathrm{BIS}(t) = B\bigl(c_e(t)\bigr) + w(t), \qquad
B(c) = E_0\left(1 - \frac{c^\gamma}{c^\gamma + C_{50}^\gamma}\right),
$$

with the propofol-only values of {cite:t}`Bouillon2004`: $E_0 = 97.4$,
$C_{50} = 4.47$ µg/mL and $\gamma = 1.43$. Reaching $\mathrm{BIS} = 50$
then takes $c_e \approx 4.3$ µg/mL. That is more than an anesthetist would
use in practice, because an opioid is normally given alongside and lowers
the propofol requirement; we leave it out to keep one input.

To create patients who differ from the textbook, we draw 16 virtual adults
and multiply each typical value by a log-normal factor. The coefficients of
variation are those reported by {cite:t}`Schuttler2000` for the volumes and
clearances (37% to 55%) and by {cite:t}`Bouillon2004` for $C_{50}$ (18%) and
$\gamma$ (30%); for $k_{e0}$ we assume 40%. Each case lasts one hour. The
offset $w(t)$ follows the stimulation profile of {cite:t}`Struys2004`,
as implemented in the Python Anesthesia Simulator
{cite:p}`AubouinPairault2023`: short bursts of $+20$ BIS points at 10 and
20 min, a dip to $-20$ at 26 min, then sustained stimulation from 27 to
56 min with bursts of up to $+30$.
The monitor adds autocorrelated noise with a standard deviation of 3 points.

### The controller as a parametric quadratic program

The controller knows the patient's age, weight, height and sex, so it uses
the Schnider and Bouillon model with these covariates, but not the patient's
own parameters. The pump receives a new rate every $\Delta = 10$ s. Because
the PK model is linear, its exact discretization under a piecewise constant
infusion is $\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k + \mathbf{b}u_k$, with
$\mathbf{x} = (a_1, a_2, a_3, c_e)$. Because $B$ is strictly decreasing, a
BIS target is a concentration target: $\mathrm{BIS} = 50$ if and only if
$c_e = B^{-1}(50 - w)$. Tracking the BIS can therefore be replaced by
tracking a concentration, which turns the receding-horizon problem into a
quadratic program. Over a horizon of 10 min (60 steps), with the rate held
for 30 s at a time (20 decisions $u_0, \dots, u_{19}$), the controller solves

$$
\begin{aligned}
\min_{\mathbf{u},\, \mathbf{s} \ge \mathbf{0}} \quad &
\sum_{j=1}^{60} \bigl(\hat c_{e,j} - c_{\text{ref}}\bigr)^2
+ \rho \sum_{i=0}^{19} u_i^2 + \mu \sum_{j=1}^{60} s_j^2 \\
\text{s.t.} \quad & \hat c_{e,j} = \mathbf{f}_j^\top \hat{\mathbf{x}} + \mathbf{g}_j^\top \mathbf{u}, \quad
\hat c_{e,j} \le c_{\max} + s_j, \quad j = 1, \dots, 60, \\
& 0 \le u_i \le u_{\max}, \quad i = 0, \dots, 19,
\end{aligned}
$$

where $\mathbf{f}_j^\top$ and $\mathbf{g}_j^\top$ are the rows of the
prediction matrices built from $\mathbf{A}$ and $\mathbf{b}$, $u_{\max} = 200$
mg/min is 1200 mL/h of 1% propofol, $\rho = 10^{-4}$ and $\mu = 10^3$.
The ceiling $c_{\max}$ is the lower of $B^{-1}(40 - \hat w)$, the
concentration at which the predicted BIS would leave the band from below, and
8 µg/mL, about twice the maintenance concentration, a cap we impose as a
design choice. It is a soft constraint, because a state constraint can become
infeasible when the estimate of $w$ jumps and the drug already given cannot
be taken back.

Only three numbers change from one solve to the next: the predicted state
$\hat{\mathbf{x}}$, the target $c_{\text{ref}} = B^{-1}(50 - \hat w)$ and the
ceiling $c_{\max}$. This is a parametric program in the sense of the start of
this chapter, with
$\boldsymbol{\theta} = (\hat{\mathbf{x}}, c_{\text{ref}}, c_{\max})$; the
Hessian and constraint matrices are fixed, so the factorization is reused
and the solver is warm-started from the previous solution.

The parameter $\hat w$ is where the measurement enters. The controller
propagates $\hat{\mathbf{x}}$ with its own model and the infusion it applied,
and filters the gap between the measured BIS $y_k$ and its own prediction:

$$
\hat w_{k+1} = \hat w_k + \alpha\,\bigl(y_k - B(\hat c_{e,k}) - \hat w_k\bigr),
\qquad \alpha = \frac{\Delta}{\tau + \Delta}, \quad \tau = 1\ \text{min}.
$$

The estimate absorbs both the surgical offset and the error of the population
model, which an offset in BIS cannot tell apart. Setting $\hat w \equiv 0$
gives the same optimizer without feedback: it is effect-site
target-controlled infusion on the population model, the open-loop scheme that
clinical pumps implement.

### Results

The cell below runs both controllers on the 16 virtual patients, with the
same noise sequence for both, and reports the performance measures of
{cite:t}`Varvel1992` computed on the noise-free BIS after the first five
minutes: the median performance error (MDPE, the bias) and the median
absolute performance error (MDAPE), in percent of the target.

```{code-cell} python
:tags: [hide-input]
:label: fig-mpc-propofol
:caption: Sixteen virtual patients under the same receding-horizon controller, without BIS feedback (left) and with it (right). Top: the stimulation offset $w(t)$. Second row: noise-free BIS of each patient (thin) and the median (thick); the shaded band is BIS 40 to 60. Third row: median infusion rate and its 10th to 90th percentile band; the first ten-second step reaches about 150 mg/kg/h and is clipped. Bottom: true effect-site concentration of each patient, with the 8 µg/mL cap the controller imposes on its own prediction.

import sys
from pathlib import Path

import numpy as np

code_directory = Path.cwd() / "code"
if str(code_directory) not in sys.path:
    sys.path.insert(0, str(code_directory))
from book_figure_theme import figure_style, show
from propofol_mpc import DT, cohort_figure, experiment, summary_table

pairs, runs = experiment(n=16, seed=6162)      # 16 patients x 2 controllers, 1 h each
table = summary_table(runs)                     # median (min, max) over patients

rows = [("time with BIS in 40-60", "in_band", 100, "%", 0),
        ("time with BIS below 40", "below_40", 100, "%", 0),
        ("MDPE (bias)", "mdpe", 1, "%", 0),
        ("MDAPE", "mdape", 1, "%", 0),
        ("lowest BIS", "min_bis", 1, "", 0),
        ("first time BIS <= 60 (min)", "induction_min", 1, "", 1),
        ("propofol over the hour (mg/kg)", "dose_mg_per_kg", 1, "", 1)]
print(f"{'median (min to max) over 16 patients':38s}{'no feedback':>22s}{'BIS feedback':>22s}")
for name, key, scale, unit, digits in rows:
    cells = []
    for c in ("open_loop", "feedback"):
        med, lo, hi = (scale * v for v in table[c][key])
        cells.append(f"{med:.{digits}f}{unit} ({lo:.{digits}f} to {hi:.{digits}f})")
    print(f"{name:38s}{cells[0]:>22s}{cells[1]:>22s}")
induction = [r.u[:12].sum() * DT / r.meta["weight"] for r in runs["feedback"]]
print(f"\npropofol given in the first 2 min: {np.median(induction):.1f} mg/kg "
      f"(range {min(induction):.1f} to {max(induction):.1f})")
t = runs["feedback"][0].t
early = (t >= 5) & (t < 10)                     # before the first stimulus
for c in ("open_loop", "feedback"):
    medians = [np.median(r.bis_true[early]) for r in runs[c]]
    print(f"{c}: median BIS from 5 to 10 min ranges from {min(medians):.0f} to {max(medians):.0f}")

with figure_style():
    fig = cohort_figure(runs)
show(fig, alt="BIS, infusion rate and effect-site concentration for 16 virtual patients, "
              "without and with BIS feedback")
```

Without feedback the controller does what the population model says, and the
patients spread out. Both controllers start from the same model-based plan,
a median of 1.2 mg/kg in the first two minutes. Before the first stimulus, the median BIS of individual patients
ranges from 32 to 60 without feedback, against 46 to 52 with it, and one
patient does not reach BIS 60 until the 23rd minute. The stimulation then pushes every curve up by the
same amount, because nothing in the loop reacts to it. With feedback, the
estimated offset absorbs the model error within a few minutes, so the bias
nearly disappears and the median absolute error is about halved. The
infusion panel shows what this costs: each burst of stimulation is answered
with a burst of drug.

Feedback does not remove two kinds of error, and both follow from the
structure of the problem rather than from tuning. The BIS spikes at the onset
of each stimulus, because the effect site responds with a time constant of
about two minutes, and no infusion can raise $c_e$ faster than that. And when
a stimulus ends, the BIS falls below 40, because the drug given to counter it
is still in the body: the optimizer stops the pump ($u_i = 0$, the lower
bound is active) and waits for elimination. The asymmetry of the input
constraint, drug in but not out, is why the time below 40 is not smaller with
feedback than without. Finally, the cap of 8 µg/mL binds for the most
resistant patients during the longest bursts. The controller then accepts a
BIS above 60 rather than raising the concentration further, a trade-off that
belongs in the problem statement and not in the solver.

The replay below shows one patient at a time. The dashed curves are the plan
computed at the last full minute: the predicted BIS and effect-site
concentration over the next ten minutes, and the planned infusion. The controller
recomputes its plan every ten seconds from a new $\hat{\mathbf{x}}$ and
$\hat w$ and applies only its first ten seconds; the replay shows one plan per
minute.

:::{iframe} ../interactive/propofol-infusion.html
:label: fig-propofol-replay
:width: 100%
:title: Propofol infusion: replay of one virtual patient
:class: propofol-infusion-replay
:placeholder: _static/propofol_infusion/cohort.svg

One virtual patient under either controller. Left: where the drug is at the
selected time (the tanks fill in proportion to concentration), the measured
BIS, and the patient's parameters next to the ones the controller assumes.
Right: noise-free BIS (thick) and measured BIS (thin), infusion rate, and
effect-site concentration, with the other controller in gray and the current
plan dashed. In the online book the figure plays the case minute by minute.
:::

## Summary and Outlook

Parametric optimization treats successive MPC problems as members of one
family rather than unrelated nonlinear programs. Sensitivity updates,
predictor-corrector steps, and learned controller approximations trade online
optimization time against approximation error and the need to detect a change
of active set or operating regime.

MPC has now produced closed-loop behavior by solving a new finite-horizon
problem after each observation. Can state-contingent decisions instead be
computed across a family of possible states before the next state is known?
[Finite-horizon dynamic programming](finite-horizon-dp.md) begins that second
construction of feedback.
