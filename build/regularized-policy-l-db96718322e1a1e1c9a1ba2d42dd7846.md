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

DDPG and TD3 handle continuous actions by amortizing $\arg\max_a q(s, a)$ into
a deterministic actor $\pi_{\boldsymbol{w}}(s)$, which relies on external
action noise for exploration. [Entropy-regularized dynamic
programming](regularized-dp.md) builds stochastic exploration directly into the
objective by replacing the hard maximum with a log-sum-exp backup,

$$
v^*(s) = \frac{1}{\beta} \log \sum_{a \in \mathcal{A}} \exp\big(\beta \, q^*(s, a)\big),
$$

where $\alpha > 0$ is the entropy weight and $\beta = 1/\alpha$ is the inverse
temperature. Over a continuous action space $\mathcal{A} \subset \mathbb{R}^m$,
that sum becomes an intractable log-partition integral:

$$
v^*(s) = \alpha \log \int_{\mathcal{A}} \exp\big(q^*(s, a) / \alpha\big) \, da.
$$

This chapter develops two distinct ways to solve entropy-regularized MDPs
without evaluating that integral directly. **Soft Actor-Critic (SAC)** stays
inside the successive-approximation template of fitted Q-iteration, amortizing
the optimal Boltzmann policy through KL minimization and the reparameterization
trick of [Gradient Estimation](gradient-estimation.md). **Path Consistency
Learning (PCL)** leaves successive approximation altogether and minimizes a
multi-step Bellman residual directly, trading stochastic-dynamics generality
for exact off-policy telescoping without importance weights. Throughout this
chapter we maintain the convention of the previous chapters: $\boldsymbol{\theta}$
denotes value or critic parameters and $\boldsymbol{w}$ denotes policy
parameters.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Rewrite the continuous soft Bellman backup as an expectation under a learned stochastic policy and derive the SAC actor loss by KL projection onto the Boltzmann distribution
- Explain how SAC combines twin critics, EMA targets, and the reparameterization trick inside the fitted Q-iteration template
- Derive the multi-step path consistency residual of PCL and explain why it requires both deterministic dynamics and entropy regularization
- Contrast successive approximation (SAC) with Bellman residual minimization (PCL) and with online trajectory sampling (MPPI)

**Prerequisites:** entropy-regularized Bellman operators and Boltzmann policies ([Entropy-Regularized DP](regularized-dp.md)), twin critics and EMA targets ([Amortized Action Optimization](amortized-action-optimization.md)), and the reparameterization trick ([Gradient Estimation](gradient-estimation.md)).
::::

## Soft Actor-Critic (SAC)

### From Intractable Integral to Tractable Expectation

Under entropy regularization, the optimal policy is the Boltzmann distribution
$\pi^*(a \mid s) = \exp((q^*(s, a) - v^*(s)) / \alpha)$. Taking logarithms and
rearranging gives $v^*(s) = q^*(s, a) - \alpha \log \pi^*(a \mid s)$, and
averaging over $a \sim \pi^*(\cdot \mid s)$ turns the intractable log-partition
integral into an expectation:

$$
v^*(s) = \mathbb{E}_{a \sim \pi^*(\cdot \mid s)}\big[q^*(s, a) - \alpha \log \pi^*(a \mid s)\big].
$$

Soft Actor-Critic {cite:p}`haarnoja2018soft,haarnoja2018sacapplications` learns
a parametric stochastic policy $\pi_{\boldsymbol{w}}(a \mid s)$ to approximate
$\pi^*$ and estimates this expectation from a single sampled action
$\tilde{a}' \sim \pi_{\boldsymbol{w}}(\cdot \mid s')$. Pairing that estimate
with TD3's twin target critics gives the soft Bellman target

$$
y = r + \gamma \left[\min_{j \in \{1, 2\}} q^j\big(s', \tilde{a}'; \boldsymbol{\theta}^j_{\text{target}}\big) - \alpha \log \pi_{\boldsymbol{w}}(\tilde{a}' \mid s')\right].
$$

Because $\pi_{\boldsymbol{w}}$ is stochastic, exploration comes from sampling
$a \sim \pi_{\boldsymbol{w}}(\cdot \mid s)$ rather than adding external
Gaussian noise.

### Matching the Boltzmann Distribution via Reparameterization

To update $\pi_{\boldsymbol{w}}$ toward the Boltzmann distribution induced by
the current critic without computing the partition function
$Z_{\boldsymbol{\theta}}(s) = \int_{\mathcal{A}} \exp(q(s, a; \boldsymbol{\theta}) / \alpha) \, da$,
SAC minimizes the expected KL divergence over states from the replay buffer:

$$
\min_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\left[
  D_{\text{KL}}\!\left(\pi_{\boldsymbol{w}}(\cdot \mid s) \,\Big\|\, \frac{\exp(q(s, \cdot; \boldsymbol{\theta}) / \alpha)}{Z_{\boldsymbol{\theta}}(s)}\right)
\right].
$$

Expanding the KL divergence and scaling by $\alpha$ isolates $\log Z_{\boldsymbol{\theta}}(s)$, which does not depend on $\boldsymbol{w}$ and drops out of the optimization:

$$
\min_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\, \mathbb{E}_{a \sim \pi_{\boldsymbol{w}}(\cdot \mid s)}
\big[\alpha \log \pi_{\boldsymbol{w}}(a \mid s) - q(s, a; \boldsymbol{\theta})\big].
$$ (eq:sac-actor-obj)

Maximizing $-q$ pushes probability mass toward high-value actions, while the
$\alpha \log \pi_{\boldsymbol{w}}$ term penalizes over-concentrated policies
and maintains entropy. Because $\boldsymbol{w}$ appears inside the sampling
distribution $\pi_{\boldsymbol{w}}(\cdot \mid s)$, SAC applies the
reparameterization trick ({eq}`eq:reparam-estimator` in
[Gradient Estimation](gradient-estimation.md)). For a squashed Gaussian policy,
samples are written as a deterministic map of independent noise,

$$
a = f_{\boldsymbol{w}}(s, \epsilon) = \tanh\!\big(\mu_{\boldsymbol{w}}(s) + \sigma_{\boldsymbol{w}}(s) \odot \epsilon\big), \qquad \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

which moves $\boldsymbol{w}$ out of the measure so backpropagation flows
through both $f_{\boldsymbol{w}}$ and the critic:

$$
\min_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\, \mathbb{E}_{\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}
\Big[\alpha \log \pi_{\boldsymbol{w}}\big(f_{\boldsymbol{w}}(s, \epsilon) \mid s\big) - \min_{j \in \{1,2\}} q^j\big(s, f_{\boldsymbol{w}}(s, \epsilon); \boldsymbol{\theta}^j\big)\Big].
$$

```{prf:algorithm} Soft Actor-Critic (SAC)
:label: sac

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, twin critics $q^1(s,a; \boldsymbol{\theta}^1), q^2(s,a; \boldsymbol{\theta}^2)$, stochastic actor $\pi_{\boldsymbol{w}}$, learning rates $\eta_q, \eta_\pi$, buffer capacity $B$, mini-batch size $b$, EMA rate $\tau$, entropy weight $\alpha$

**Output:** Critic parameters $\boldsymbol{\theta}^1, \boldsymbol{\theta}^2$, actor parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}^1_0, \boldsymbol{\theta}^2_0, \boldsymbol{w}_0$ randomly
2. $\boldsymbol{\theta}^1_{\text{target}} \leftarrow \boldsymbol{\theta}^1_0$, $\boldsymbol{\theta}^2_{\text{target}} \leftarrow \boldsymbol{\theta}^2_0$
3. Initialize replay buffer $\mathcal{B}$ with capacity $B$
4. $t \leftarrow 0$
5. **while** training **do**
    1. Observe state $s$, sample $a \sim \pi_{\boldsymbol{w}_t}(\cdot \mid s)$, execute $a$, observe $r, s'$
    2. Store $(s,a,r,s')$ in $\mathcal{B}$, replacing oldest if full
    3. Sample mini-batch $\{(s_i,a_i,r_i,s_i')\}_{i=1}^b$ from $\mathcal{B}$
    4. **// Critic update: soft Bellman target with twin minimum**
    5. **for** each $s'_i$ **do** sample $\tilde{a}'_i \sim \pi_{\boldsymbol{w}_t}(\cdot \mid s'_i)$
    6. $y_i \leftarrow r_i + \gamma \left[\min_{j \in \{1,2\}} q^j(s'_i, \tilde{a}'_i; \boldsymbol{\theta}^j_{\text{target}}) - \alpha \log \pi_{\boldsymbol{w}_t}(\tilde{a}'_i \mid s'_i)\right]$
    7. **for** $j \in \{1, 2\}$ **do** $\boldsymbol{\theta}^j_{t+1} \leftarrow \boldsymbol{\theta}^j_t - \eta_q \nabla_{\boldsymbol{\theta}^j} \frac{1}{b}\sum_{i=1}^b \big(q^j(s_i,a_i;\boldsymbol{\theta}^j_t) - y_i\big)^2$
    8. **// Actor update: reparameterized KL projection**
    9. **for** each $s_i$ **do** sample $\epsilon_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and set $\hat{a}_i = f_{\boldsymbol{w}_t}(s_i, \epsilon_i)$
    10. $\boldsymbol{w}_{t+1} \leftarrow \boldsymbol{w}_t - \eta_\pi \nabla_{\boldsymbol{w}} \frac{1}{b}\sum_{i=1}^b \left[\alpha \log \pi_{\boldsymbol{w}_t}(\hat{a}_i \mid s_i) - \min_{j \in \{1,2\}} q^j(s_i, \hat{a}_i; \boldsymbol{\theta}^j_{t+1})\right]$
    11. **// EMA target updates**
    12. **for** $j \in \{1, 2\}$ **do** $\boldsymbol{\theta}^j_{\text{target}} \leftarrow \tau \boldsymbol{\theta}^j_{t+1} + (1-\tau)\boldsymbol{\theta}^j_{\text{target}}$
    13. $t \leftarrow t + 1$
6. **return** $\boldsymbol{\theta}^1_t, \boldsymbol{\theta}^2_t, \boldsymbol{w}_t$
```

SAC sits squarely inside the fitted Q-iteration design space of
[Amortized Action Optimization](amortized-action-optimization.md): it uses a
replay buffer, twin target critics updated by EMA, and an amortized actor. The
only structural changes from TD3 are the entropy-regularized target and the
reparameterized stochastic actor.

## Path Consistency Learning (PCL)

DDPG, TD3, and SAC all compute frozen targets and fit a critic to them, which
is **successive approximation** ($v_{k+1} = \Proj \Bellman v_k$). Path
Consistency Learning {cite:p}`Nachum2017` solves the entropy-regularized
Bellman equation by **Bellman residual minimization**, the least-squares
criterion of [Parametric Value Functions](weighted-residual-methods.md):
instead of iterating an operator with target networks, it minimizes the squared
residual of an exact multi-step identity directly.

### The Path Consistency Property

Consider a general entropy-regularized policy $\pi$. Its soft value function is
an expectation over actions,

$$
v^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[q^\pi(s, a) - \alpha \log \pi(a \mid s)\big],
$$ (eq:v-general-policy)

so for a single observed action $a$, the quantity $q^\pi(s, a) - \alpha \log
\pi(a \mid s)$ differs from $v^\pi(s)$ by zero-mean sampling noise. For the
**optimal** Boltzmann policy $\pi^*(a \mid s) = \exp((q^*(s, a) - v^*(s)) / \alpha)$,
however, that expectation collapses to a pointwise identity that holds for
every action $a \in \mathcal{A}$:

$$
v^*(s) = q^*(s, a) - \alpha \log \pi^*(a \mid s) \qquad \text{for all } a \in \mathcal{A}.
$$ (eq:v-q-exact-boltzmann)

Suboptimal actions have lower $q^*(s, a)$ and correspondingly smaller
$\pi^*(a \mid s)$, so $-\alpha \log \pi^*(a \mid s)$ increases by the exact
amount needed to recover $v^*(s)$ without sampling error.

Now suppose the dynamics are **deterministic**, $s_{t+1} = f(s_t, a_t)$, so
the Q-function Bellman equation has no next-state expectation:
$q^*(s_t, a_t) = r_t + \gamma v^*(s_{t+1})$. Take any $d$-step trajectory
segment $(s_0, a_0, r_0, \ldots, s_d)$. Starting from
$v^*(s_0) = q^*(s_0, a_0) - \alpha \log \pi^*(a_0 \mid s_0)$ and substituting
$q^*(s_t, a_t) = r_t + \gamma v^*(s_{t+1})$ followed by
{eq}`eq:v-q-exact-boltzmann` at every step telescopes the sum exactly:

$$
v^*(s_0) = \sum_{t=0}^{d-1} \gamma^t \big[r_t - \alpha \log \pi^*(a_t \mid s_t)\big] + \gamma^d v^*(s_d).
$$ (eq:path-consistency-exact)

Moving all terms to one side defines the **path consistency residual**:

$$
R(s_0:s_d; \pi^*, v^*) = v^*(s_0) - \gamma^d v^*(s_d) - \sum_{t=0}^{d-1} \gamma^t \big[r_t - \alpha \log \pi^*(a_t \mid s_t)\big] = 0.
$$ (eq:path-residual)

Because {eq}`eq:v-q-exact-boltzmann` holds for every action,
{eq}`eq:path-residual` vanishes for *every* observed trajectory segment,
regardless of which behavior policy generated the actions. Off-policy
multi-step learning therefore requires no importance weights.

### Structural Requirements

PCL relies on two assumptions, each of which removes a specific obstacle:

1. **Deterministic dynamics (avoiding double sampling).** With parametric
   approximations $v_{\boldsymbol{\theta}}$ and $\pi_{\boldsymbol{w}}$, PCL
   minimizes the expected squared residual $\mathbb{E}[R^2]$. Under stochastic
   transitions $s' \sim p(\cdot \mid s, a)$, optimality requires
   $\mathbb{E}[R] = 0$, whereas
   $$
   \mathbb{E}[R^2] = (\mathbb{E}[R])^2 + \operatorname{Var}(R) \ge (\mathbb{E}[R])^2.
   $$
   Minimizing $\mathbb{E}[R^2]$ conflates the Bellman error with transition
   variance and biases the solution away from $(v^*, \pi^*)$. Computing an
   unbiased gradient of $(\mathbb{E}[R])^2$, namely
   $2\,\mathbb{E}[R]\,\mathbb{E}[\nabla R]$, requires two independent
   next-state samples from the same $(s, a)$ pair, which is Baird's **double
   sampling problem** {cite:p}`Baird1995`. Deterministic transitions set
   $\operatorname{Var}(R) = 0$, making $\mathbb{E}[R^2] = (\mathbb{E}[R])^2$
   exact.

2. **Entropy regularization (all-action consistency).** Under the hard-max
   Bellman operator, $v^*(s) = \max_{a'} q^*(s, a')$ gives equality
   $v^*(s) = q^*(s, a)$ only for optimal actions and an inequality
   $v^*(s) > q^*(s, a)$ for every suboptimal action. Multi-step telescoping
   therefore breaks on the first off-policy action. The log-probability term
   in {eq}`eq:v-q-exact-boltzmann` converts that inequality into an exact
   pointwise equality for every action.

| **Requirement** | **Obstacle removed** |
|:----------------|:---------------------|
| Deterministic dynamics | Double-sampling bias ($\mathbb{E}[R^2] = (\mathbb{E}[R])^2$) |
| Entropy regularization | Hard-max inequality on suboptimal actions (all-action consistency {eq}`eq:v-q-exact-boltzmann`) |

### The PCL Objective and Algorithm

For parametric approximations $(v_{\boldsymbol{\theta}}, \pi_{\boldsymbol{w}})$,
let

$$
R_i = R(s_i:s_{i+d}; \boldsymbol{\theta}, \boldsymbol{w})
= v_{\boldsymbol{\theta}}(s_i) - \gamma^d v_{\boldsymbol{\theta}}(s_{i+d})
  - \sum_{t=0}^{d-1} \gamma^t \big[r_{i+t} - \alpha \log \pi_{\boldsymbol{w}}(a_{i+t} \mid s_{i+t})\big].
$$

PCL minimizes the squared residual $\frac{1}{2}\sum_i R_i^2$ directly by
gradient descent, with no target networks and no separate target-fitting loop:

$$
\begin{align*}
\boldsymbol{w}_{k+1} &= \boldsymbol{w}_k + \eta_\pi \sum_i R_i \cdot \alpha \sum_{t=0}^{d-1} \gamma^t \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}_k}(a_{i+t} \mid s_{i+t}), \\
\boldsymbol{\theta}_{k+1} &= \boldsymbol{\theta}_k - \eta_v \sum_i R_i \left[\nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_i) - \gamma^d \nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_{i+d})\right].
\end{align*}
$$

```{prf:algorithm} Path Consistency Learning (PCL)
:label: pcl

**Input:** Deterministic MDP $s_{t+1} = f(s_t, a_t)$, value function $v_{\boldsymbol{\theta}}$, policy $\pi_{\boldsymbol{w}}$, entropy weight $\alpha$, path length $d$, learning rates $\eta_v, \eta_\pi$, replay buffer capacity $B$

**Output:** Value parameters $\boldsymbol{\theta}$, policy parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}_0$, $\boldsymbol{w}_0$ and replay buffer $\mathcal{B}$ with capacity $B$
2. $k \leftarrow 0$
3. **while** training **do**
    1. Roll out trajectory $\tau$ with $\pi_{\boldsymbol{w}_k}$ and store in $\mathcal{B}$ (dropping oldest if full)
    2. Sample trajectory $\tau'$ from $\mathcal{B}$
    3. **for** each $d$-step segment $(s_i, a_i, r_i, \ldots, s_{i+d})$ in $\tau'$ **do**
        1. $R_i \leftarrow v_{\boldsymbol{\theta}_k}(s_i) - \gamma^d v_{\boldsymbol{\theta}_k}(s_{i+d}) - \sum_{t=0}^{d-1} \gamma^t \big[r_{i+t} - \alpha \log \pi_{\boldsymbol{w}_k}(a_{i+t} \mid s_{i+t})\big]$
        2. $\boldsymbol{\theta}_{k+1} \leftarrow \boldsymbol{\theta}_k - \eta_v R_i \big[\nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_i) - \gamma^d \nabla_{\boldsymbol{\theta}} v_{\boldsymbol{\theta}_k}(s_{i+d})\big]$
        3. $\boldsymbol{w}_{k+1} \leftarrow \boldsymbol{w}_k + \eta_\pi \alpha R_i \sum_{t=0}^{d-1} \gamma^t \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}_k}(a_{i+t} \mid s_{i+t})$
    4. $k \leftarrow k + 1$
4. **return** $\boldsymbol{\theta}_k$, $\boldsymbol{w}_k$
```

For finite action spaces, separate value and policy networks can be replaced by
a **unified Q-network** $q(s, a; \boldsymbol{\theta})$ that defines both
$v_{\boldsymbol{\theta}}(s) = \alpha \log \sum_a \exp(q(s, a; \boldsymbol{\theta}) / \alpha)$
and $\pi_{\boldsymbol{\theta}}(a \mid s) = \exp((q(s, a; \boldsymbol{\theta}) - v_{\boldsymbol{\theta}}(s)) / \alpha)$.
At $d = 1$, this unified residual reduces to the one-step soft Bellman residual
$R = q(s, a; \boldsymbol{\theta}) - r - \gamma v_{\boldsymbol{\theta}}(s')$.
Taking $\alpha \to 0$ recovers the negative $d$-step advantage, though unlike
on-policy actor-critic methods, PCL's residual couples $v$ and $\pi$ through
the optimality condition rather than policy evaluation.

### SAC Versus PCL: Successive Approximation Against Residual Minimization

| **Aspect** | **SAC** | **PCL** |
|:-----------|:--------|:--------|
| Solution strategy | Successive approximation (fit to targets) | Bellman residual minimization ($\min \sum R_i^2$) |
| Target networks | Required (EMA outer-iteration boundary) | None |
| Temporal horizon | Single-step backup ($y = r + \gamma v_{\text{soft}}(s')$) | Multi-step paths ($d \ge 1$) |
| Off-policy data | Replay buffer (one-step bootstrap) | Any trajectory, no importance weights |
| Dynamics assumption | General stochastic MDPs | Deterministic transitions $s' = f(s, a)$ |
| Amortization level | Amortizes the Boltzmann action policy | Amortizes solving the soft Bellman equation |

## Connections: Online Sampling and First-Order Methods

### Model Predictive Path Integral Control

The exponential Boltzmann form of SAC and PCL resembles the tilted trajectory
distribution of [Model Predictive Path Integral
Control](model-predictive-path-integral-control.md#sec-mppi), but the two
regularize different objects. SAC regularizes a state-conditional action policy,
whereas MPPI regularizes a distribution over finite-horizon control sequences
relative to a reference law {cite:p}`Williams2017InformationTheoretic` (in the
[continuous-time path-integral
derivation](path-integral-stochastic-control.md#sec-path-integral-control),
an uncontrolled diffusion whose noise covariance matches the quadratic control
cost). Neither derivation identifies an arbitrary MPPI implementation with SAC
or PCL's soft Bellman fixed point.

Computationally, they sit on opposite sides of the amortization trade-off. An
actor network invests computation offline so that deployment requires one
forward pass; MPPI spends $KHL$ model evaluations online (for $K$ sequences,
horizon $H$, and $L$ disturbance scenarios), warm-started by shifting the
previous nominal plan, and adapts immediately if the cost function changes.

| **Aspect** | **Learned actor (DDPG / TD3 / SAC)** | **MPPI** |
|:-----------|:-------------------------------------|:---------|
| Action selection | Single policy-network forward pass | Repeated batches of model rollouts |
| Reuse across decisions | Trained parameters | Shifted nominal control sequence |
| Deployment model | Not required | Rollout model required |
| Error sources | Function approximation, estimation, optimization | Model error, discretization, proposal, finite sampling |
| Changed objective | Typically requires retraining | Enters the next rollout immediately |

### Euler Equation Methods

NFQCA, DDPG, TD3, SAC, and PCL all train policies from a Bellman equation or
its residual. Computational economics {cite:p}`Judd1992,Rust1996,ndp` pursues
a distinct route for smooth deterministic control problems $s' = f(s, a)$:
parameterize $\pi_{\boldsymbol{w}}(s)$ and solve the first-order optimality
condition (the **Euler equation**),

$$
\frac{\partial r(s, a)}{\partial a}\Big|_{a = \pi^*(s)}
+ \gamma \, \frac{\partial v^*(s')}{\partial s'}\Big|_{s' = f(s, \pi^*(s))} \,
  \frac{\partial f(s, a)}{\partial a}\Big|_{a = \pi^*(s)}
= 0.
$$

When dynamics are affine in the controlled state, envelope theorems eliminate
$v^*$ to yield a closed functional equation $\mathcal{E}(\pi)(s) = 0$ in the
policy alone, which can be solved by collocation or Galerkin projection with
Newton-type root-finding. Like actor networks, Euler methods amortize control
into a policy map $\pi_{\boldsymbol{w}}$, but they replace Bellman fixed-point
iteration with first-order root-finding and require differentiable dynamics.

## Summary

SAC and PCL extend entropy-regularized dynamic programming to continuous
policies without evaluating the log-partition integral. SAC remains within
fitted Q-iteration: it fits twin critics to soft Bellman targets and projects
a reparameterized Gaussian policy onto the Boltzmann distribution by KL
minimization. PCL instead minimizes a multi-step path consistency residual
directly, avoiding target networks and importance weights at the cost of
requiring deterministic dynamics and nonzero entropy regularization.

Both algorithms still derive their policy objective from a Bellman optimality
relation. [Policy Gradients and Actor-Critic](policy-gradients.md) drops the
Bellman optimality equation as the policy objective and differentiates expected
return directly via trajectory score functions, bringing value functions back
as variance-reducing baselines and critics.

## Exercises

:::{exercise} Online optimization versus amortization
:label: ex-amortization-check-2

Contrast MPPI and a learned actor network in terms of online computation,
model requirements, and approximation error.
:::

:::{solution} ex-amortization-check-2
:class: dropdown

MPPI spends $KHL$ model rollouts at every decision and requires a rollout
model at deployment, avoiding persistent policy-approximation error at the
price of model, discretization, proposal, and finite-sampling errors. A
learned actor needs only one forward pass online and no deployment model, but
carries approximation error from fitting the critic and actor and must be
retrained when the objective changes.
:::

:::{exercise} Why SAC ignores the partition function
:label: ex-rpl-sac-kl

Expand
$D_{\text{KL}}\big(\pi_{\boldsymbol{w}}(\cdot \mid s) \,\|\, \exp(q(s, \cdot; \boldsymbol{\theta}) / \alpha) / Z_{\boldsymbol{\theta}}(s)\big)$
to derive {eq}`eq:sac-actor-obj`, and explain why the intractable integral
$Z_{\boldsymbol{\theta}}(s)$ disappears from the actor gradient.
:::

:::{solution} ex-rpl-sac-kl
:class: dropdown

Writing out the KL divergence gives

$$
\mathbb{E}_{a \sim \pi_{\boldsymbol{w}}(\cdot \mid s)}\left[
  \log \pi_{\boldsymbol{w}}(a \mid s) - \frac{1}{\alpha} q(s, a; \boldsymbol{\theta}) + \log Z_{\boldsymbol{\theta}}(s)
\right].
$$

Multiplying by $\alpha > 0$ gives
$\mathbb{E}_{a \sim \pi_{\boldsymbol{w}}}[\alpha \log \pi_{\boldsymbol{w}}(a \mid s) - q(s, a; \boldsymbol{\theta})] + \alpha \log Z_{\boldsymbol{\theta}}(s)$.
Because $Z_{\boldsymbol{\theta}}(s)$ depends only on $s$ and $\boldsymbol{\theta}$
(and not on $\boldsymbol{w}$), its gradient with respect to $\boldsymbol{w}$ is
zero, so dropping it leaves the optimal $\boldsymbol{w}$ and all actor
gradients unchanged.
:::

:::{exercise} Exact path consistency on a suboptimal action
:label: ex-rpl-pcl-check

Consider a one-step deterministic transition from $s_0$ with two actions
$a \in \{0, 1\}$, entropy weight $\alpha = 1$, discount $\gamma = 0.5$, and
optimal values $q^*(s_0, 0) = 2$, $q^*(s_0, 1) = 0$.

1. Compute $v^*(s_0)$ and the optimal Boltzmann probabilities $\pi^*(0 \mid s_0)$ and $\pi^*(1 \mid s_0)$.
2. Verify numerically that $q^*(s_0, a) - \alpha \log \pi^*(a \mid s_0) = v^*(s_0)$ for *both* the optimal action $a = 0$ and the suboptimal action $a = 1$.
3. Explain why the analogous identity fails for the hard-max operator ($\alpha = 0$).
:::

:::{solution} ex-rpl-pcl-check
:class: dropdown

1. $v^*(s_0) = \log(e^2 + e^0) = \log(e^2 + 1) \approx 2.1269$. Then
   $\pi^*(0 \mid s_0) = e^2 / (e^2 + 1) \approx 0.8808$ and
   $\pi^*(1 \mid s_0) = 1 / (e^2 + 1) \approx 0.1192$.
2. For $a = 0$: $2 - \log(e^2 / (e^2 + 1)) = 2 - (2 - \log(e^2 + 1)) = \log(e^2 + 1) = v^*(s_0)$.
   For $a = 1$: $0 - \log(1 / (e^2 + 1)) = \log(e^2 + 1) = v^*(s_0)$.
3. Under hard-max, $v^*(s_0) = \max(2, 0) = 2$. At the suboptimal action $a = 1$, $q^*(s_0, 1) = 0 < 2 = v^*(s_0)$, and there is no log-probability term to close the gap into an equality.
:::

:::{exercise} Double sampling under stochastic transitions
:label: ex-rpl-double-sampling

Suppose a state-action pair $(s, a)$ has zero reward, $\gamma = 1$, and
transitions with equal probability $1/2$ to $s'_1$ (value $v(s'_1) = 0$) or
$s'_2$ (value $v(s'_2) = 2$). Compare the minimum of $(\mathbb{E}[v(s) - v(s')])^2$
with the minimum of $\mathbb{E}[(v(s) - v(s'))^2]$ when $v(s')$ is held fixed
versus when $v(s'_1)$ and $v(s'_2)$ are also free parameters. Why does this
illustrate Baird's double-sampling bias for residual minimization?
:::

:::{solution} ex-rpl-double-sampling
:class: dropdown

When $v(s')$ is fixed, both objectives are minimized at $v(s) = \mathbb{E}[v(s')] = 1$,
though $\mathbb{E}[(v(s) - v(s'))^2] = (v(s) - 1)^2 + 1$ retains a floor of
$\operatorname{Var}(v(s')) = 1$. When $v(s'_1)$ and $v(s'_2)$ are also
optimized jointly (as in Bellman residual minimization), the gradient with
respect to $v(s')$ pushes $v(s'_1)$ and $v(s'_2)$ toward each other to shrink
$\operatorname{Var}(v(s'))$, biasing the solution away from the true Bellman
fixed point. Deterministic transitions set $\operatorname{Var}(v(s')) = 0$,
eliminating the gap.
:::
