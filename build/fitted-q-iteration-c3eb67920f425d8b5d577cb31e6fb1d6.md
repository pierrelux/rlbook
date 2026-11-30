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

# Deep Q-Networks: Target Networks, Replay and Online Data

The [previous chapter](monte-carlo-bellman-estimation.md) ended with fitted
Q-iteration on a fixed dataset: an outer loop constructs Bellman targets, and
an inner loop fits a regressor to them. This chapter opens that inner loop.
Allowing the inner optimizer to take a variable budget of $K$ gradient steps
and flattening the two nested loops into one step counter produces the online
and target networks of DQN. Letting the dataset evolve into a replay buffer
yields DQN, Double DQN, and, at the limit $K = 1$ with a single transition,
Q-learning. A unified design-space table organizes these choices, and the
chapter closes with losses that model Bellman-target noise better than squared
error.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Flatten the nested loops of neural fitted Q-iteration into DQN and explain the roles of the online and target networks
- Explain Double DQN as a one-line target change and Q-learning as the $K = 1$, $B = 1$ limit of DQN
- Place any fitted Q-iteration variant in the design space of buffer, target function, inner budget, initialization, and loss
- Choose a regression loss for Bellman targets as a noise model (Gaussian, Gumbel, or categorical)

**Prerequisites:** fitted Q-iteration on a fixed batch, action values, maximization bias, and the deadly triad ([Fitted Value Methods](monte-carlo-bellman-estimation.md)).
::::

(sec-fqi-flattening)=
## From Nested Loops to Target Networks

In batch neural fitted Q-iteration (NFQI), the outer loop computes Bellman
targets from the current parameters $\boldsymbol{\theta}_n$, and the inner loop
takes $K$ warm-started gradient steps from $\boldsymbol{\theta}_n^{(0)} =
\boldsymbol{\theta}_n$:

$$
\boldsymbol{\theta}_n^{(k+1)} = \boldsymbol{\theta}_n^{(k)} - \alpha \nabla_{\boldsymbol{\theta}} \mathcal{L}\big(\boldsymbol{\theta}_n^{(k)}; \mathcal{D}_n^{\text{fit}}\big), \qquad k = 0, \ldots, K - 1,
$$

setting $\boldsymbol{\theta}_{n+1} = \boldsymbol{\theta}_n^{(K)}$.

```{prf:algorithm} Neural Fitted Q-Iteration with Variable Inner Budget
:label: nfqi-explicit-inner

**Input:** Offline dataset $\mathcal{D}$, Q-network $q(s,a; \boldsymbol{\theta})$, discount $\gamma$, learning rate $\alpha$, inner step budget $K$

**Output:** Parameters $\boldsymbol{\theta}$

1. Initialize $\boldsymbol{\theta}_0$ randomly; $n \leftarrow 0$
2. **repeat** $\quad$ // **Outer loop (value iteration)**
    1. Build targets $y_i \leftarrow r_i + \gamma \max_{a' \in A} q(s'_i, a'; \boldsymbol{\theta}_n)$ for all $(s_i, a_i, r_i, s'_i) \in \mathcal{D}$
    2. $\boldsymbol{\theta}_n^{(0)} \leftarrow \boldsymbol{\theta}_n$ $\quad$ // Warm start
    3. **for** $k = 0, \ldots, K - 1$ **do** $\quad$ // **Inner loop ($K$ gradient steps)**
        1. $\boldsymbol{\theta}_n^{(k+1)} \leftarrow \boldsymbol{\theta}_n^{(k)} - \alpha \nabla_{\boldsymbol{\theta}} \mathcal{L}\big(\boldsymbol{\theta}_n^{(k)}; \mathcal{D}_n^{\text{fit}}\big)$
    4. $\boldsymbol{\theta}_{n+1} \leftarrow \boldsymbol{\theta}_n^{(K)}$; $n \leftarrow n + 1$
3. **until** training complete
4. **return** $\boldsymbol{\theta}_n$
```

The targets stay frozen at $\boldsymbol{\theta}_n$ for all $K$ inner steps; the
inner iterates $\boldsymbol{\theta}_n^{(k)}$ never enter a target. Warm
starting from $\boldsymbol{\theta}_n$ and stopping after a finite budget $K$
rather than at full convergence are the two departures from standard supervised
learning that carry through everything below.

### Flattening into One Loop and EMA Target Updates

Replace the pair of indices $(n, k)$ by a single global counter $t = nK + k$,
so that $n = \lfloor t/K \rfloor$ and $k = t \bmod K$. The frozen outer
parameters $\boldsymbol{\theta}_n$ become a separate copy called the **target
network** $\boldsymbol{\theta}_{\text{target}}$, refreshed only when $t$
crosses a multiple of $K$. The actively updated inner iterate
$\boldsymbol{\theta}_n^{(k)}$ becomes the **online network**
$\boldsymbol{\theta}_t$. Nothing changes mathematically: a target network is
simply the outer-iteration boundary of fitted Q-iteration held in memory.

Instead of hard copies every $K$ steps, the target network can track the online
network smoothly at every step via an **exponential moving average** (EMA, or
Polyak averaging):

$$
\boldsymbol{\theta}_{\text{target}} \leftarrow \tau\,\boldsymbol{\theta}_{t+1} + (1 - \tau)\,\boldsymbol{\theta}_{\text{target}}, \qquad \tau \in (0, 1).
$$

With small $\tau \in [10^{-3}, 10^{-2}]$, the target lags the online network by
roughly $(1 - \tau)/\tau \approx 1/\tau$ steps without discrete jumps. This
update is standard in DDPG {cite}`lillicrap2015continuous`, TD3
{cite}`fujimoto2018addressing`, and SAC {cite}`haarnoja2018soft`.

(sec-fqi-online)=
## DQN, Double DQN, and the Q-Learning Limit

Flattened NFQI sampled from a fixed dataset $\mathcal{D}$. Allowing the dataset
to evolve turns it into **Deep Q-Network (DQN)** {cite}`mnih2013atari`: a
circular **replay buffer** $\mathcal{B}_t$ of capacity $B$ appends each new
transition and drops the oldest, inducing a slowly moving empirical
distribution $\hat{P}_{\mathcal{B}_t}$. Each gradient step uses a mini-batch of
$b$ transitions drawn uniformly from $\mathcal{B}_t$, while the online network
$\boldsymbol{\theta}_t$ doubles as the data-collecting behavior policy via
$\varepsilon$-greedy action selection.

```{prf:algorithm} Deep Q-Network (DQN)
:label: dqn

**Input:** MDP $(S, A, P, R, \gamma)$, Q-network $q(s,a; \boldsymbol{\theta})$, learning rate $\alpha$, target period $K$, buffer capacity $B$, mini-batch size $b$, exploration rate $\varepsilon$

**Output:** Parameters $\boldsymbol{\theta}_t$

1. Initialize $\boldsymbol{\theta}_0$ randomly; $\boldsymbol{\theta}_{\text{target}} \leftarrow \boldsymbol{\theta}_0$; initialize empty buffer $\mathcal{B}$ of capacity $B$; $t \leftarrow 0$
2. **while** training **do**
    1. Observe state $s$; take $a \leftarrow \arg\max_{a'} q(s,a';\boldsymbol{\theta}_t)$ with prob. $1-\varepsilon$, else random $a \in A$
    2. Execute $a$, observe $r, s'$, and insert $(s,a,r,s')$ into $\mathcal{B}$ (dropping oldest if full)
    3. Sample mini-batch $\{(s_i,a_i,r_i,s'_i)\}_{i=1}^b$ uniformly from $\mathcal{B}$
    4. Compute targets: $y_i \leftarrow r_i + \gamma \max_{a' \in A} q(s'_i, a'; \boldsymbol{\theta}_{\text{target}})$
    5. Gradient step: $\boldsymbol{\theta}_{t+1} \leftarrow \boldsymbol{\theta}_t - \alpha \nabla_{\boldsymbol{\theta}} \frac{1}{b}\sum_{i=1}^b \big(q(s_i,a_i;\boldsymbol{\theta}_t) - y_i\big)^2$
    6. $t \leftarrow t + 1$
    7. **if** $t \bmod K = 0$ **then** $\boldsymbol{\theta}_{\text{target}} \leftarrow \boldsymbol{\theta}_t$ $\quad$ // Or EMA at every step
3. **return** $\boldsymbol{\theta}_t$
```

DQN typically sets $B \approx 10^6$, $b = 32$, and $K \approx 10^4$. All three
elements of the deadly triad ([Fitted Value
Methods](monte-carlo-bellman-estimation.md#sec-mc-deadly-triad)) are present:
nonlinear function approximation, bootstrapping, and off-policy data from older
policies. Holding targets fixed for $K$ steps, warm-starting each inner fit,
and averaging over a large buffer keep divergence in check. Theoretical
analyses show that a target network with parameter regularization restores
convergence for linear off-policy Q-learning {cite}`ZhangYaoWhiteson2021`,
characterize target networks as partially fitted iterations {cite}`Fellows2023`,
and demonstrate that layer normalization can stabilize TD even without a target
network {cite}`Gallici2025`.

(sec-fqi-double-dqn)=
### Double DQN: One-Line Target Change

DQN's target uses $\boldsymbol{\theta}_{\text{target}}$ both to select the best
next action and to evaluate it, inheriting the upward evaluation bias of
{ref}`sec-mc-overestimation`. **Double DQN** {cite}`van2016deep` changes only
line 2.4 of {prf:ref}`dqn`, decoupling selection (online network) from
evaluation (target network):

$$
a^*_i = \arg\max_{a' \in A} q(s'_i, a'; \boldsymbol{\theta}_t), \qquad
y_i = r_i + \gamma \, q(s'_i, a^*_i; \boldsymbol{\theta}_{\text{target}}).
$$

Because $\boldsymbol{\theta}_{\text{target}}$ is a delayed copy of
$\boldsymbol{\theta}_t$, the two networks are not strictly independent, but
their errors were fitted to different targets and are substantially less
correlated than using one network twice.

### Q-Learning as the $K = 1, B = 1$ Limit

At the opposite end of the spectrum from batch FQI, setting $B = 1$, $b = 1$,
and $K = 1$ in {prf:ref}`dqn` removes both the replay buffer and the target
network. Each transition $(s, a, r, s')$ is used once and discarded, giving
**Q-learning** {cite}`watkins1989learning`:

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_t \, \delta_t \, \nabla_{\boldsymbol{\theta}} q(s, a; \boldsymbol{\theta}_t),
\qquad
\delta_t = r + \gamma \max_{a' \in A} q(s', a'; \boldsymbol{\theta}_t) - q(s, a; \boldsymbol{\theta}_t).
$$

The scalar $\delta_t$ is the **TD error**, a single-sample estimate of the
Bellman residual $\Bellman q - q$, and the update is a Robbins-Monro stochastic
approximation step with semi-gradient $\nabla_{\boldsymbol{\theta}} q$. With a
tabular representation, $\boldsymbol{\phi}(s,a) = \boldsymbol{e}_{(s,a)}$, this
becomes $Q(s,a) \leftarrow Q(s,a) + \alpha_t \delta_t$.

Tabular Q-learning converges under $\sum_t \alpha_t = \infty$, $\sum_t
\alpha_t^2 < \infty$, and infinite visits to every pair
{cite}`watkins1992qlearning,jaakkola1994convergence,tsitsiklis1994asynchronous`.
By the **ODE method** {cite}`kushner2003stochastic,borkar2000ode`, as step
sizes shrink, the recursion tracks the expected-drift ODE

$$
\frac{dQ(s,a)}{dt} = (\Bellman Q)(s,a) - Q(s,a),
$$

whose unique equilibrium is $Q^*$ and for which $\|Q - Q^*\|_\infty$ is a
Lyapunov function because $\Bellman$ is a sup-norm contraction. With linear or
neural approximators, projection enters the drift and no general convergence
guarantee holds.

(sec-fqi-design-space)=
## The Design Space of Fitted Q-Iteration

Every algorithm above shares one two-level template with three coordinates:

1. **Buffer $\mathcal{B}_t$ (empirical law $\hat{P}_{\mathcal{B}_t}$):** a fixed batch $\mathcal{D}$, a circular replay buffer of size $B$, or a single transition ($B = 1$).
2. **Target map $g(s, a, r, s'; \boldsymbol{\theta})$:** hard max, decoupled Double DQN max, or smooth log-sum-exp from [Entropy-Regularized DP](regularized-dp.md).
3. **Inner fit $(\ell, \boldsymbol{\theta}_{\text{init}}, K)$:** regression loss $\ell$, cold or warm initialization, and optimization budget $K$ (or EMA rate $\tau$).

Pushing transitions through $g$ induces the regression distribution
$\hat{P}_n^{\text{fit}} = (\mathrm{id}, g(\cdot; \boldsymbol{\theta}_n))_\#
\hat{P}_{\mathcal{B}_n}$, and each outer step minimizes the empirical risk
$\mathbb{E}_{((s,a), y) \sim \hat{P}_n^{\text{fit}}}[\ell(q(s,a;\boldsymbol{\theta}), y)]$.

Two axes organize the entire family. The **replay ratio**, defined as the
average number of gradient-update uses per collected transition, interpolates
between sample-average approximation and stochastic approximation:

$$
\text{Replay ratio} = \begin{cases}
N_{\text{outer}} \cdot K b / N & \text{batch (}N_{\text{outer}}\text{ outer steps, }K\text{ updates of size }b\text{ on }N\text{ tuples)} \\
b & \text{DQN (one mini-batch of size } b \text{ per collected transition)} \\
1 & \text{Q-learning (each transition used once).}
\end{cases}
$$

In parallel, the **inner budget $K$** spans converged fits ($K = \infty$: FQI,
NFQI), partial fits ($1 < K < \infty$ or EMA: DQN, Double DQN, Soft Q), and
single-step updates ($K = 1, B = 1$: Q-learning).

```{prf:remark} Two notions of bootstrap
:class: dropdown

Sampling mini-batches from $\hat{P}_{\mathcal{B}_t}$ approximates expectations
under $P$ by resampling the empirical measure (the statistical bootstrap).
Computing $y = r + \gamma \max_{a'} q(s',a';\boldsymbol{\theta})$ substitutes
a current estimate for the unknown continuation value (the temporal-difference
bootstrap, which creates maximization bias). The buffer controls the first;
the target function and loss control the second.
```

| **Algorithm** | **Approximator** | **Target $g$** | **Fit budget** | **Init** | **Data** | **Bias fix** |
|:--------------|:-----------------|:---------------|:---------------|:---------|:---------|:-------------|
| FQI {cite}`ernst2005tree` | Extra trees | Hard max | Full ($K=\infty$) | Cold | Fixed batch | Frozen splits (averager) |
| NFQI {cite}`riedmiller2005neural` | Neural net | Hard max | Full ($K=\infty$) | Warm | Fixed batch | None |
| Q-learning {cite}`watkins1989learning` | Any | Hard max | $K=1$ | Warm | $B=1$ | None |
| DQN {cite}`mnih2013atari` | Deep net | Hard max | $K$ steps (target net) | Warm | Replay buffer | None |
| Double DQN {cite}`van2016deep` | Deep net | Decoupled max | $K$ steps (target net) | Warm | Replay buffer | Double estimation |
| Soft Q {cite}`haarnoja2017reinforcement` | Neural net | Log-sum-exp | $K$ steps or EMA | Warm | Replay buffer | Smooth max |

The continuous-action algorithms NFQCA, DDPG, and TD3 add one further axis (an
actor network replacing $\max_{a'}$) and are developed in the
[next chapter](amortized-action-optimization.md).

## Regression Losses as Noise Models

At fixed targets, the inner fit minimizes
$\mathbb{E}[\ell(q(s,a;\boldsymbol{\theta}), y)]$. Choosing $\ell$ specifies a
noise model for the Bellman targets: squared error corresponds to symmetric
Gaussian noise, whereas targets built from a maximum are skewed and noisy. Two
alternatives improve stability in practice.

### Gumbel Regression (Extreme Q-Learning)

By extreme value theory, the maximum of light-tailed errors has right-skewed
Gumbel tails. Extreme Q-Learning (XQL) {cite}`garg2023extreme` models
$y_i = q^*(s_i, a_i) + \varepsilon_i$ with $\varepsilon_i \sim
\text{Gumbel}(0, \beta)$. Writing $u_i = q(s_i, a_i; \boldsymbol{\theta}) - y_i$,
the negative log-likelihood gives the convex **Gumbel loss** and its derivative:

$$
\mathcal{L}_{\text{Gumbel}}(\boldsymbol{\theta}) = \sum_i \left[\exp\!\left(\frac{u_i}{\beta}\right) - \frac{u_i}{\beta} - 1\right],
\qquad
\frac{\partial \mathcal{L}_{\text{Gumbel}}}{\partial q} = \frac{1}{\beta}\left[\exp\!\left(\frac{q - y}{\beta}\right) - 1\right].
$$

For underestimates ($q < y$), the gradient saturates near $-1/\beta$, so a
noisy upward outlier pulls $q$ up only linearly; for overestimates ($q > y$),
the gradient grows exponentially, pushing values conservatively downward
({numref}`fig-gumbel-loss`). Note that soft Q-learning uses Gumbel noise to
smooth the *target* (log-sum-exp), whereas XQL keeps the hard max in the target
and changes the *loss*.

```{code-cell} python
:tags: [hide-input]
:label: fig-gumbel-loss
:caption: Gumbel regression against squared error, as functions of the error $q - y$ of a prediction. (a) The loss $\exp(u/\beta) - u/\beta - 1$ grows exponentially for overestimates ($q > y$) and linearly for underestimates; a smaller temperature $\beta$ makes the asymmetry sharper. (b) Its derivative with respect to $q$, which sets how hard the fit pushes back: steep for overestimates, flat near $-1/\beta$ for underestimates, while the derivative of squared error (dashed) is symmetric.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

code_directory = Path.cwd() / "code"
if str(code_directory) not in sys.path:
    sys.path.insert(0, str(code_directory))
from book_figure_theme import INK, MUTED, PALETTE, figure_style, show

error = np.linspace(-3, 3, 500)                       # q - y
betas = {0.5: PALETTE["vermilion"], 1.0: PALETTE["orange"], 2.0: PALETTE["blue"]}

with figure_style():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for beta, color in betas.items():
        ax.plot(error, np.exp(error / beta) - error / beta - 1, color=color)
        bx.plot(error, (np.exp(error / beta) - 1) / beta, color=color)
    ax.plot(error, error ** 2, color=MUTED, lw=1, ls="--")
    bx.plot(error, 2 * error, color=MUTED, lw=1, ls="--")
    for axis in (ax, bx):
        axis.axvline(0, color=MUTED, lw=.6)
        axis.set_xlabel("error $q - y$")
        axis.set_xlim(-3, 3)
    ax.set_ylim(0, 10)
    bx.set_ylim(-5, 10)
    ax.text(1.0, 9.2, r"$\beta = 0.5$", color=betas[0.5], fontsize=8.5, ha="right")
    ax.text(1.75, 8.0, r"$\beta = 1$", color=betas[1.0], fontsize=8.5, ha="right")
    ax.text(2.95, 3.2, r"$\beta = 2$", color=betas[2.0], fontsize=8.5, ha="right")
    ax.text(-2.0, 7.4, "squared\nerror", color=MUTED, fontsize=8.5)
    bx.text(-2.9, -3.8, "squared\nerror", color=MUTED, fontsize=8.5)
    ax.set_ylabel("loss")
    bx.set_ylabel(r"derivative with respect to $q$")
    ax.set_title("(a) Gumbel loss")
    bx.set_title("(b) Its gradient")
    fig.tight_layout(w_pad=2)
show(fig)
```

### Classification-Based Q-Learning

A second option keeps the same Bellman targets but replaces scalar regression
with categorical cross-entropy on a fixed value grid $z_1 < \cdots < z_K$. The
network outputs logits $\ell_{\boldsymbol{\theta}}(s, a) \in \mathbb{R}^K$,
yielding probabilities $p_{\boldsymbol{\theta}}(k \mid s, a) =
\operatorname{softmax}(\ell_{\boldsymbol{\theta}}(s,a))_k$ and scalar value
$q(s, a; \boldsymbol{\theta}) = \sum_{k=1}^K z_k \, p_{\boldsymbol{\theta}}(k \mid s, a)$.
Each scalar target $y \in [z_j, z_{j+1}]$ is converted into a distribution by
**two-hot encoding** (linear barycentric interpolation on the value axis,
{numref}`fig-two-hot`):

$$
q_j(y) = \frac{z_{j+1} - y}{z_{j+1} - z_j}, \qquad
q_{j+1}(y) = \frac{y - z_j}{z_{j+1} - z_j}, \qquad
q_k(y) = 0 \text{ for } k \notin \{j, j+1\},
$$

so that $\sum_k z_k q_k(y) = y$.

```{code-cell} python
:tags: [hide-input]
:label: fig-two-hot
:caption: Two-hot encoding on 11 bins spanning $[-5, 5]$. (a) The target $y = 0.7$ puts weight $0.7$ on the bin at $1$ and $0.3$ on the bin at $0$, the barycentric coordinates of $0.7$ between them, so that the weighted average of the bins is $0.7$ again. (b) Three targets, each spread over the two bins around it.

def two_hot(y, bins):
    """Weights q_k(y): linear interpolation of y between the two bins around it."""
    q = np.zeros(len(bins))
    y = np.clip(y, bins[0], bins[-1])
    j = min(np.searchsorted(bins, y, side="right") - 1, len(bins) - 2)
    t = (y - bins[j]) / (bins[j + 1] - bins[j])
    q[j], q[j + 1] = 1 - t, t
    return q

bins = np.linspace(-5, 5, 11)
with figure_style():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    q = two_hot(0.7, bins)
    ax.bar(bins, q, width=.55, color=PALETTE["blue"])
    ax.axvline(0.7, ymax=.88, color=PALETTE["vermilion"], lw=1.2, ls="--")
    ax.text(0.7, 1.0, "$y = 0.7$", color=PALETTE["vermilion"], fontsize=8.5, ha="center")
    for k in np.flatnonzero(q):
        side = 1 if bins[k] > 0.7 else -1
        ax.text(bins[k] + .35 * side, q[k] - .03, f"{q[k]:.1f}", ha="left" if side > 0 else "right",
                va="top", fontsize=8.5, color=INK)
    ax.text(-4.8, .55, rf"$\Sigma_k\, z_k\, q_k(y) = {bins @ q:.1f}$", fontsize=8.5, color=INK)
    ax.set_title("(a) One target")
    for y, color, shift in ((-2.3, PALETTE["green"], -.18), (0.7, PALETTE["blue"], 0), (3.8, PALETTE["purple"], .18)):
        bx.bar(bins + shift, two_hot(y, bins), width=.18, color=color)
        bx.text(y, 1.0, f"$y = {y}$", color=color, fontsize=8.5, ha="center")
    bx.set_title("(b) Three targets")
    for axis in (ax, bx):
        axis.set_xticks(bins, [f"${b:.0f}$" for b in bins])
        axis.set_xlabel("bin value $z_k$")
    ax.set_ylabel("weight $q_k(y)$")
    ax.set_ylim(0, 1.12)
    fig.tight_layout(w_pad=2)
show(fig)
```

Training minimizes cross-entropy
$\mathcal{L}_{\text{CE}}(\boldsymbol{\theta}) = -\mathbb{E}[\sum_k q_k(y) \log p_{\boldsymbol{\theta}}(k \mid s, a)]$,
whose logit gradient is $p_{\boldsymbol{\theta}} - q$: bounded regardless of
target scale, clipped at the grid endpoints, and smoothed across neighboring
bins. {cite:t}`farebrother2024stop` showed that replacing squared error with a
Gaussian-smoothed categorical loss (HL-Gauss) preserves performance when
scaling DQN and CQL to large ResNet value networks.

## Exercises

:::{exercise} Two loops
:label: ex-fqi-check-1

What happens in the outer loop and the inner loop of fitted Q-iteration?
:::

:::{solution} ex-fqi-check-1
:class: dropdown

The outer loop freezes the current Q-function and constructs Bellman targets. The inner loop fits a new function approximator to those targets.
:::

:::{exercise} Frozen targets
:label: ex-fqi-check-3

What instability does a target network reduce?
:::

:::{solution} ex-fqi-check-3
:class: dropdown

It slows the movement of regression targets. Without it, each gradient step moves both the predictions and the targets simultaneously.
:::

:::{exercise} Indices of a flattened loop
:label: ex-fqi-indices

DQN copies its target network every $K = 500$ gradient steps.

1. At global step $t = 12{,}345$, which outer iteration $n$ and inner step $k$ of {prf:ref}`nfqi-explicit-inner` is it?
2. Which parameters computed the targets used at that step?
3. Hard copies every $K$ steps have average age $(K - 1)/2$; EMA with rate $\tau$ has average age $(1 - \tau)/\tau$. Which $\tau$ matches $K = 10^4$?
:::

:::{solution} ex-fqi-indices
:class: dropdown

1. $n = \lfloor 12{,}345/500 \rfloor = 24$ and $k = 12{,}345 - 24 \times 500 = 345$.
2. $\boldsymbol{\theta}_{24}$, copied into $\boldsymbol{\theta}_{\text{target}}$ at step $12{,}000$.
3. $(1 - \tau)/\tau = (K - 1)/2 \implies \tau = 2/(K + 1) \approx 2 \times 10^{-4}$. Typical DDPG/TD3 values $\tau \in [10^{-3}, 10^{-2}]$ correspond to hard copies every $200$ to $2{,}000$ steps.
:::

:::{exercise} One Double DQN target
:label: ex-fqi-double-target

A transition has $r = 0.5$, successor $s'$, and $\gamma = 0.9$. At $s'$, the
online network predicts $(1.0, 1.3, 0.9)$ and the target network predicts
$(1.2, 1.0, 1.1)$ for three actions.

1. Compute the DQN target and the Double DQN target.
2. Suppose the true values at $s'$ are $(1.0, 1.0, 1.0)$. Which target is closer to the truth, and which bias from {ref}`sec-mc-overestimation` does the other exhibit?
:::

:::{solution} ex-fqi-double-target
:class: dropdown

1. DQN: $0.5 + 0.9 \times \max(1.2, 1.0, 1.1) = 1.58$. Double DQN: online selects action 2, target evaluates it at $1.0$, giving $0.5 + 0.9 \times 1.0 = 1.40$.
2. The true target is $1.40$. Double DQN hits it exactly, while DQN overestimates by $0.18$ due to evaluation bias from reusing the same network to select and value the winning action.
:::

:::{exercise} The deadly triad, algorithm by algorithm
:label: ex-fqi-triad

For each algorithm, identify which elements of the deadly triad are present and
what, if anything, guarantees convergence: (1) tree-based FQI with frozen
partitions, (2) batch NFQI, (3) DQN, (4) tabular Q-learning, (5) on-policy
linear fitted policy evaluation.
:::

:::{solution} ex-fqi-triad
:class: dropdown

1. Bootstrapping and off-policy data, but frozen-split trees are averagers, so {prf:ref}`santos-vigo-aguiar-stability` guarantees stability.
2. All three; no general guarantee (warm starts and fixed targets mitigate divergence).
3. All three with an evolving buffer; no guarantee (target network, warm start, and large buffer mitigate).
4. Bootstrapping and off-policy data, but a table is an averager; converges by the ODE method under decreasing step sizes and full coverage.
5. Linear features and bootstrapping, but on-policy data, so the projected operator contracts in the $\xi$-norm ({ref}`sec-abe-convergence`).
:::

:::{exercise} Losses as noise models
:label: ex-fqi-losses

1. Show that squared error is maximum likelihood for Gaussian target noise and Gumbel loss is maximum likelihood for $\varepsilon = y - q \sim \text{Gumbel}(0, \beta)$ with density $\frac{1}{\beta}\exp(-\varepsilon/\beta - e^{-\varepsilon/\beta})$.
2. Which property from earlier chapters does two-hot encoding reuse on the value axis?
:::

:::{solution} ex-fqi-losses
:class: dropdown

1. Gaussian negative log-likelihood is $(q - y)^2/(2\sigma^2) + \text{const}$. For Gumbel noise $\varepsilon = y - q = -u$, the negative log-likelihood is $\varepsilon/\beta + e^{-\varepsilon/\beta} + \text{const} = e^{u/\beta} - u/\beta + \text{const}$, giving the Gumbel loss up to $-1$.
2. Linear interpolation with nonnegative weights summing to one ({prf:ref}`backward-recursion-interp`), making the target map an averager ({prf:ref}`gordon-averager`) on the value axis.
:::

:::{exercise} A buffer of your own design
:label: ex-fqi-open

Take the inference-scheduling MDP of the previous chapter. Design a behavior
policy that collects 50,000 transitions with minimal state-action coverage
while keeping the fitted policy within 2% of optimal, relating your design to
the action gap near the switching curve.
:::

:::{solution} ex-fqi-open
:class: dropdown

Concentrate samples near the switching curve where action values are nearly
tied (action gap $\le 1.24$) and ranking errors are likely, spending few
transitions far from the boundary where any coarse fit ranks actions correctly.
:::

## Summary

Flattening the nested inner loop of neural fitted Q-iteration yields DQN's
online and target networks: the target network stores the outer-iteration
boundary, while the inner budget $K$ (or EMA rate $\tau$) and replay buffer
size $B$ span FQI, NFQI, DQN, Double DQN, and Q-learning in one design space.
Viewing the inner loss as a noise model further motivates Gumbel regression and
categorical cross-entropy over squared error.

Next, [Amortized Action Optimization](amortized-action-optimization.md) removes
the last discrete-action bottleneck, evaluating $\max_{a'} q(s', a')$, by
learning a continuous actor network.
