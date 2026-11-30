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

# Regularized and Residual-Based Policy Learning

[Entropy-regularized dynamic programming](regularized-dp.md) replaces the hard
maximum with a smooth log-sum-exp backup, yielding stochastic policies with
exploration built into the objective. Over continuous actions
$\mathcal{A} \subset \mathbb{R}^m$, however, the soft value becomes an
intractable log-partition integral:

$$
v^*(s) = \alpha \log \int_{\mathcal{A}} \exp\!\big(q^*(s, a) / \alpha\big) \, da, \qquad \alpha > 0.
$$

Two algorithms bypass this integral in different ways. **Soft Actor-Critic
(SAC)** stays inside the fitted Q-iteration template, amortizing the optimal
Boltzmann policy via KL projection and the reparameterization trick. **Path
Consistency Learning (PCL)** leaves successive approximation altogether and
minimizes a multi-step Bellman residual directly, gaining off-policy
telescoping without importance weights when dynamics are deterministic.
Throughout, $\boldsymbol{\theta}$ denotes critic or value parameters and
$\boldsymbol{w}$ denotes policy parameters.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Rewrite the continuous soft Bellman backup as an expectation and derive SAC's actor loss by KL projection onto the Boltzmann distribution
- Explain how SAC combines twin critics, EMA targets, and reparameterization inside the fitted Q-iteration template
- Derive the PCL path residual and explain why it requires both deterministic dynamics and entropy regularization
- Contrast successive approximation (SAC), residual minimization (PCL), and online sampling (MPPI)

**Prerequisites:** entropy-regularized Bellman operators ([Entropy-Regularized DP](regularized-dp.md)), twin critics and EMA ([Amortized Action Optimization](amortized-action-optimization.md)), and reparameterization ([Gradient Estimation](gradient-estimation.md)).
::::

## Soft Actor-Critic (SAC)

Under entropy regularization, the optimal policy is the Boltzmann density
$\pi^*(a \mid s) = \exp((q^*(s, a) - v^*(s)) / \alpha)$. Taking logs gives
$v^*(s) = q^*(s, a) - \alpha \log \pi^*(a \mid s)$, and taking expectations
under $\pi^*$ turns the log-partition integral into a sampleable expectation:

$$
v^*(s) = \mathbb{E}_{a \sim \pi^*(\cdot \mid s)}\big[q^*(s, a) - \alpha \log \pi^*(a \mid s)\big].
$$

**SAC** {cite:p}`haarnoja2018soft,haarnoja2018sacapplications` learns a
stochastic actor $\pi_{\boldsymbol{w}}(a \mid s)$ to approximate $\pi^*$ and
combines single-sample soft backups with TD3's twin target critics:

$$
y_i = r_i + \gamma \left[\min_{j \in \{1, 2\}} q^j\big(s'_i, \tilde{a}'_i; \boldsymbol{\theta}^j_{\text{target}}\big) - \alpha \log \pi_{\boldsymbol{w}}(\tilde{a}'_i \mid s'_i)\right], \qquad \tilde{a}'_i \sim \pi_{\boldsymbol{w}}(\cdot \mid s'_i).
$$

To push $\pi_{\boldsymbol{w}}$ toward the Boltzmann distribution induced by the
current critic without computing $Z_{\boldsymbol{\theta}}(s) = \int \exp(q(s, a;
\boldsymbol{\theta}) / \alpha)\,da$, SAC minimizes the KL divergence averaged
over buffer states:

$$
\min_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\left[
  D_{\text{KL}}\!\left(\pi_{\boldsymbol{w}}(\cdot \mid s) \,\Big\|\, \frac{\exp(q(s, \cdot; \boldsymbol{\theta}) / \alpha)}{Z_{\boldsymbol{\theta}}(s)}\right)
\right].
$$

Scaling by $\alpha$ isolates $\alpha \log Z_{\boldsymbol{\theta}}(s)$, which
is independent of $\boldsymbol{w}$ and drops out, leaving

$$
\min_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\, \mathbb{E}_{a \sim \pi_{\boldsymbol{w}}(\cdot \mid s)}
\big[\alpha \log \pi_{\boldsymbol{w}}(a \mid s) - q(s, a; \boldsymbol{\theta})\big].
$$ (eq:sac-actor-obj)

Applying the reparameterization trick ({eq}`eq:reparam-estimator`) to a
squashed Gaussian policy $a = f_{\boldsymbol{w}}(s, \epsilon) =
\tanh(\mu_{\boldsymbol{w}}(s) + \sigma_{\boldsymbol{w}}(s) \odot \epsilon)$
with $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ moves $\boldsymbol{w}$
out of the sampling distribution so backpropagation flows directly through
$f_{\boldsymbol{w}}$ and the critic.

```{prf:algorithm} Soft Actor-Critic (SAC)
:label: sac

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, twin critics $q^1(\cdot;\boldsymbol{\theta}^1), q^2(\cdot;\boldsymbol{\theta}^2)$, stochastic actor $\pi_{\boldsymbol{w}}$, learning rates $\eta_q, \eta_\pi$, buffer capacity $B$, mini-batch size $b$, EMA rate $\tau$, entropy weight $\alpha$

**Output:** Critic parameters $\boldsymbol{\theta}^1_t, \boldsymbol{\theta}^2_t$, actor parameters $\boldsymbol{w}_t$

1. Initialize $\boldsymbol{\theta}^1_0, \boldsymbol{\theta}^2_0, \boldsymbol{w}_0$; copy targets $\boldsymbol{\theta}^1_{\text{target}}, \boldsymbol{\theta}^2_{\text{target}}$; empty buffer $\mathcal{B}$; $t \leftarrow 0$
2. **while** training **do**
    1. Sample $a \sim \pi_{\boldsymbol{w}_t}(\cdot \mid s)$, execute $a$, observe $r, s'$, store $(s,a,r,s')$ in $\mathcal{B}$
    2. Sample mini-batch $\{(s_i,a_i,r_i,s'_i)\}_{i=1}^b$ from $\mathcal{B}$
    3. **Critic update:** sample $\tilde{a}'_i \sim \pi_{\boldsymbol{w}_t}(\cdot \mid s'_i)$, form $y_i \leftarrow r_i + \gamma \big[\min_{j \in \{1,2\}} q^j(s'_i, \tilde{a}'_i; \boldsymbol{\theta}^j_{\text{target}}) - \alpha \log \pi_{\boldsymbol{w}_t}(\tilde{a}'_i \mid s'_i)\big]$, and take a gradient step on $\frac{1}{b}\sum_i (q^j(s_i,a_i;\boldsymbol{\theta}^j_t) - y_i)^2$ for $j \in \{1, 2\}$
    4. **Actor update:** draw $\epsilon_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, set $\hat{a}_i = f_{\boldsymbol{w}_t}(s_i, \epsilon_i)$, and step $\boldsymbol{w}_{t+1} \leftarrow \boldsymbol{w}_t - \eta_\pi \nabla_{\boldsymbol{w}} \frac{1}{b}\sum_i \big[\alpha \log \pi_{\boldsymbol{w}_t}(\hat{a}_i \mid s_i) - \min_{j \in \{1,2\}} q^j(s_i, \hat{a}_i; \boldsymbol{\theta}^j_{t+1})\big]$
    5. **EMA target sync:** $\boldsymbol{\theta}^j_{\text{target}} \leftarrow \tau \boldsymbol{\theta}^j_{t+1} + (1-\tau)\boldsymbol{\theta}^j_{\text{target}}$ for $j \in \{1, 2\}$; $t \leftarrow t + 1$
3. **return** $\boldsymbol{\theta}^1_t, \boldsymbol{\theta}^2_t, \boldsymbol{w}_t$
```

SAC preserves the entire fitted Q-iteration template of TD3: replay buffer,
twin EMA critics, and amortized actor. Replacing deterministic targets and
action noise with soft backups and a reparameterized stochastic actor builds
exploration directly into the objective.

## Path Consistency Learning (PCL)

DDPG, TD3, and SAC are **successive approximation** methods ($v_{k+1} =
\Proj \Bellman v_k$). **Path Consistency Learning (PCL)** {cite:p}`Nachum2017`
instead solves the soft Bellman equation by **Bellman residual minimization**
([Parametric Value Functions](weighted-residual-methods.md)): minimizing a
squared multi-step residual directly, with no target networks.

### Multi-Step Path Consistency

For a general policy $\pi$, the soft value is an expectation over actions,

$$
v^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[q^\pi(s, a) - \alpha \log \pi(a \mid s)\big],
$$ (eq:v-general-policy)

so individual actions carry sampling error. For the **optimal** Boltzmann
policy $\pi^*(a \mid s) = \exp((q^*(s, a) - v^*(s)) / \alpha)$, that average
collapses into a pointwise identity valid for *every* action $a \in \mathcal{A}$:

$$
v^*(s) = q^*(s, a) - \alpha \log \pi^*(a \mid s) \qquad \text{for all } a \in \mathcal{A}.
$$ (eq:v-q-exact-boltzmann)

Low-value actions carry a correspondingly large $-\alpha \log \pi^*(a \mid s)$
term that balances $q^*(s, a)$ exactly. Under **deterministic dynamics**
$s_{t+1} = f(s_t, a_t)$, we also have $q^*(s_t, a_t) = r_t + \gamma v^*(s_{t+1})$
with no next-state expectation. Substituting these two identities along any
$d$-step trajectory segment $(s_0, a_0, r_0, \ldots, s_d)$ telescopes cleanly:

$$
v^*(s_0) = \sum_{t=0}^{d-1} \gamma^t \big[r_t - \alpha \log \pi^*(a_t \mid s_t)\big] + \gamma^d v^*(s_d).
$$ (eq:path-consistency-exact)

Moving all terms to one side defines the **path consistency residual**:

$$
R(s_0:s_d; \pi^*, v^*) = v^*(s_0) - \gamma^d v^*(s_d) - \sum_{t=0}^{d-1} \gamma^t \big[r_t - \alpha \log \pi^*(a_t \mid s_t)\big] = 0.
$$ (eq:path-residual)

Because {eq}`eq:path-residual` holds deterministically for every action
sequence, off-policy trajectories from a replay buffer require no importance
weights.

### Two Structural Requirements

1. **Deterministic dynamics (avoiding double sampling).** PCL minimizes
   $\mathbb{E}[R^2]$, whereas optimality requires $\mathbb{E}[R] = 0$. Since
   $\mathbb{E}[R^2] = (\mathbb{E}[R])^2 + \operatorname{Var}(R)$, stochastic
   transitions bias the minimizer toward shrinking transition variance unless
   two independent next states are drawn from every $(s, a)$ (Baird's **double
   sampling problem** {cite:p}`Baird1995`). Deterministic dynamics set
   $\operatorname{Var}(R) = 0$.
2. **Entropy regularization (all-action consistency).** Under hard-max,
   $v^*(s) > q^*(s, a)$ is a strict inequality for suboptimal actions, breaking
   multi-step telescoping on the first off-policy step. The $-\alpha \log \pi^*$
   term in {eq}`eq:v-q-exact-boltzmann` turns that inequality into an exact
   equality for every action.

### Objective and Algorithm

With parametric $(v_{\boldsymbol{\theta}}, \pi_{\boldsymbol{w}})$, PCL
minimizes $\frac{1}{2}\sum_i R_i^2$ directly by gradient descent.

```{prf:algorithm} Path Consistency Learning (PCL)
:label: pcl

**Input:** Deterministic MDP $s_{t+1} = f(s_t, a_t)$, value $v_{\boldsymbol{\theta}}$, policy $\pi_{\boldsymbol{w}}$, entropy weight $\alpha$, path length $d$, learning rates $\eta_v, \eta_\pi$, buffer capacity $B$

**Output:** Value parameters $\boldsymbol{\theta}_k$, policy parameters $\boldsymbol{w}_k$

1. Initialize $\boldsymbol{\theta}_0, \boldsymbol{w}_0$ and replay buffer $\mathcal{B}$ of capacity $B$; $k \leftarrow 0$
2. **while** training **do**
    1. Roll out trajectory $\tau$ with $\pi_{\boldsymbol{w}_k}$, store in $\mathcal{B}$, and sample trajectory $\tau'$ from $\mathcal{B}$
    2. **for** each $d$-step segment $(s_i, a_i, r_i, \ldots, s_{i+d})$ in $\tau'$ **do**
        1. $R_i \leftarrow v_{\boldsymbol{\theta}_k}(s_i) - \gamma^d v_{\boldsymbol{\theta}_k}(s_{i+d}) - \sum_{t=0}^{d-1} \gamma^t \big[r_{i+t} - \alpha \log \pi_{\boldsymbol{w}_k}(a_{i+t} \mid s_{i+t})\big]$
        2. $\boldsymbol{\theta}_{k+1} \leftarrow \boldsymbol{\theta}_k - \eta_v R_i \big[\nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_i) - \gamma^d \nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_{i+d})\big]$
        3. $\boldsymbol{w}_{k+1} \leftarrow \boldsymbol{w}_k + \eta_\pi \alpha R_i \sum_{t=0}^{d-1} \gamma^t \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}_k}(a_{i+t} \mid s_{i+t})$
    3. $k \leftarrow k + 1$
3. **return** $\boldsymbol{\theta}_k, \boldsymbol{w}_k$
```

For finite actions, a single Q-network $q(s, a; \boldsymbol{\theta})$ can unify
both networks via $v_{\boldsymbol{\theta}}(s) = \alpha \log \sum_a \exp(q/\alpha)$
and $\pi_{\boldsymbol{\theta}}(a \mid s) = \exp((q - v_{\boldsymbol{\theta}})/\alpha)$;
at $d = 1$, $R$ becomes the one-step soft Bellman residual.

| **Aspect** | **SAC** | **PCL** |
|:-----------|:--------|:--------|
| Solution strategy | Successive approximation (fit to targets) | Bellman residual minimization ($\min \sum R_i^2$) |
| Target networks | Required (EMA) | None |
| Horizon | One-step backup | Multi-step paths ($d \ge 1$) |
| Off-policy data | Replay buffer (one-step) | Any trajectory, no importance weights |
| Dynamics | General stochastic MDPs | Deterministic transitions $s' = f(s, a)$ |

## Connections: Online Sampling and First-Order Methods

**Model Predictive Path Integral Control (MPPI).** The Boltzmann form of SAC
resembles the tilted trajectory distribution of
[MPPI](model-predictive-path-integral-control.md#sec-mppi)
{cite:p}`Williams2017InformationTheoretic`, but MPPI regularizes finite-horizon
control sequences relative to a reference law (matching an uncontrolled
diffusion in [continuous-time path-integral
control](path-integral-stochastic-control.md#sec-path-integral-control)) rather
than solving a state-conditional soft Bellman equation. Computationally, they
sit at opposite ends of amortization: an actor pays compute offline for a fast
forward pass, whereas MPPI spends $KHL$ model rollouts online and adapts
immediately to new objectives.

| **Aspect** | **Learned actor (DDPG / TD3 / SAC)** | **MPPI** |
|:-----------|:-------------------------------------|:---------|
| Online compute | One network forward pass | $KHL$ model rollouts per step |
| Deployment model | Not required | Rollout model required |
| Changed objective | Typically requires retraining | Enters the next rollout immediately |
| Main error sources | Function approximation, estimation | Model error, discretization, proposal, sampling |

**Euler equation methods.** Computational economics
{cite:p}`Judd1992,Rust1996,ndp` offers a third route for smooth deterministic
control $s' = f(s, a)$: parameterize $\pi_{\boldsymbol{w}}(s)$ and solve the
first-order optimality condition
$\partial_a r(s, a) + \gamma\,\partial_{s'} v^*(s')\,\partial_a f(s, a) = 0$
at $a = \pi^*(s)$ (using envelope theorems to eliminate $v^*$ in affine-dynamics
problems) by collocation and Newton root-finding rather than Bellman fixed-point
iteration.

## Summary

SAC and PCL bypass the continuous log-partition integral of entropy-regularized
DP from two directions: SAC fits twin EMA critics to soft targets and trains a
reparameterized stochastic actor by KL projection, while PCL minimizes a
multi-step path consistency residual directly under deterministic dynamics.
[Policy Gradients and Actor-Critic](policy-gradients.md) drops Bellman
optimality as the policy objective and differentiates expected return directly
using trajectory likelihood ratios.

## Exercises

:::{exercise} Online optimization versus amortization
:label: ex-amortization-check-2

Contrast MPPI and a learned actor network in terms of online computation,
model requirements, and approximation error.
:::

:::{solution} ex-amortization-check-2
:class: dropdown

MPPI spends $KHL$ model rollouts per decision and needs a deployment model,
avoiding persistent actor approximation error at the cost of model,
discretization, proposal, and sampling errors. An actor needs one forward pass
and no model online, but carries critic/actor approximation error and must be
retrained when the objective changes.
:::

:::{exercise} Why SAC ignores the partition function
:label: ex-rpl-sac-kl

Expand
$D_{\text{KL}}\big(\pi_{\boldsymbol{w}}(\cdot \mid s) \,\|\, \exp(q(s, \cdot; \boldsymbol{\theta}) / \alpha) / Z_{\boldsymbol{\theta}}(s)\big)$
to derive {eq}`eq:sac-actor-obj`, and explain why $Z_{\boldsymbol{\theta}}(s)$
drops out of the actor gradient.
:::

:::{solution} ex-rpl-sac-kl
:class: dropdown

Scaling the KL divergence by $\alpha$ gives
$\mathbb{E}_{a \sim \pi_{\boldsymbol{w}}}[\alpha \log \pi_{\boldsymbol{w}}(a \mid s) - q(s, a; \boldsymbol{\theta})] + \alpha \log Z_{\boldsymbol{\theta}}(s)$.
Since $Z_{\boldsymbol{\theta}}(s)$ does not depend on $\boldsymbol{w}$, its
gradient with respect to $\boldsymbol{w}$ is zero.
:::

:::{exercise} Exact path consistency on a suboptimal action
:label: ex-rpl-pcl-check

For a deterministic state $s_0$ with $\alpha = 1$, $q^*(s_0, 0) = 2$, and
$q^*(s_0, 1) = 0$: compute $v^*(s_0)$ and $\pi^*(\cdot \mid s_0)$, verify
$q^*(s_0, a) - \alpha \log \pi^*(a \mid s_0) = v^*(s_0)$ for *both* actions,
and explain why hard-max ($\alpha = 0$) fails on $a = 1$.
:::

:::{solution} ex-rpl-pcl-check
:class: dropdown

$v^*(s_0) = \log(e^2 + 1) \approx 2.1269$, with $\pi^*(0 \mid s_0) = e^2/(e^2+1)$
and $\pi^*(1 \mid s_0) = 1/(e^2+1)$. Plugging either action into
$q^*(s_0, a) - \log \pi^*(a \mid s_0)$ gives $\log(e^2 + 1) = v^*(s_0)$. Under
hard-max, $v^*(s_0) = 2 > 0 = q^*(s_0, 1)$, leaving an inequality.
:::

:::{exercise} Double sampling under stochastic transitions
:label: ex-rpl-double-sampling

Suppose $(s, a)$ has zero reward, $\gamma = 1$, and transitions equally to
$s'_1$ or $s'_2$. Show why minimizing $\mathbb{E}[(v(s) - v(s'))^2]$ jointly
over $(v(s), v(s'_1), v(s'_2))$ biases the solution when $v(s'_1) \neq v(s'_2)$,
and why deterministic transitions remove the bias.
:::

:::{solution} ex-rpl-double-sampling
:class: dropdown

$\mathbb{E}[(v(s) - v(s'))^2] = (v(s) - \mathbb{E}[v(s')])^2 + \operatorname{Var}(v(s'))$.
Optimizing $v(s'_1)$ and $v(s'_2)$ jointly pulls them toward each other to
reduce $\operatorname{Var}(v(s'))$, biasing the solution away from the Bellman
fixed point. Deterministic transitions set $\operatorname{Var}(v(s')) = 0$.
:::
