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

# Amortized Action Optimization

The [previous chapter](fitted-q-iteration.md) organized discrete-action value
learning around a single template: a buffer $\mathcal{B}_t$ inducing an
empirical distribution $\hat{P}_{\mathcal{B}_t}$, a target function $g$, and a
regression fit with budget $K$. Every algorithm in that table, from batch FQI
to DQN and Double DQN, evaluates $\max_{a' \in \mathcal{A}} q(s', a';
\boldsymbol{\theta})$ by enumerating the action set.

When actions are continuous ($\mathcal{A} \subset \mathbb{R}^m$) or
combinatorial, enumeration is impossible. Each Bellman target becomes a
nonlinear optimization problem over $\mathcal{A}$, and acting greedily at
deployment requires solving the same optimization problem at every decision.
**Amortized action optimization** moves that search into training by learning a
parametric **actor** $\pi_{\boldsymbol{w}}(s)$ that approximates $\arg\max_a
q(s, a; \boldsymbol{\theta})$, so that target evaluation and deployment reduce
to a single forward pass. Carrying this modification through the fitted
Q-iteration template produces NFQCA in the batch setting, DDPG online with
replay buffers and target networks, and TD3 when twin critics and delayed
updates are added to control overestimation.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Explain why continuous action spaces break the target computation of fitted Q-iteration and how amortization replaces repeated optimization with a learned actor
- Derive the deterministic actor update as backpropagation through a differentiable critic
- Place NFQCA, DDPG, and TD3 in the fitted Q-iteration design space by their buffer, target function, inner budgets, and bias controls
- Contrast Double DQN's decoupled evaluation with TD3's pessimistic twin-critic minimum, target smoothing, and delayed policy updates

**Prerequisites:** the nested-to-flattened view of fitted Q-iteration, target networks, EMA updates, and maximization bias ([Deep Q-Networks](fitted-q-iteration.md), [Fitted Value Methods](monte-carlo-bellman-estimation.md)).
::::

## Explicit Optimization and Its Cost

In fitted Q-iteration on a batch of transitions $\mathcal{B} = \{(s_i, a_i, r_i,
s'_i)\}_{i=1}^N$, each outer iteration builds a regression dataset by
evaluating the sampled Bellman target at every transition and fitting
$\boldsymbol{\theta}_{n+1}$ to those targets. When $\mathcal{A}$ is
continuous, the hard maximum in the target requires calling a numerical solver
$\texttt{maximize}$ at every next state $s'_i$.

```{prf:algorithm} Fitted Q-Iteration with Explicit Optimization
:label: fitted-q-iteration-explicit

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, transition dataset $\mathcal{B}$, Q-function approximator $q(s,a; \boldsymbol{\theta})$, maximum iterations $N$, tolerance $\varepsilon > 0$

**Output:** Parameters $\boldsymbol{\theta}$ for Q-function approximation

1. Initialize $\boldsymbol{\theta}_0$
2. $n \leftarrow 0$
3. **repeat**
    1. $\mathcal{D}_n^{\text{fit}} \leftarrow \emptyset$ $\quad$ // Regression dataset
    2. **for** each $(s,a,r,s') \in \mathcal{B}$ **do**
        1. $y_{s,a} \leftarrow r + \gamma \, \texttt{maximize}\big(q(s', \cdot; \boldsymbol{\theta}_n)\big)$
        2. $\mathcal{D}_n^{\text{fit}} \leftarrow \mathcal{D}_n^{\text{fit}} \cup \{((s,a), y_{s,a})\}$
    3. $\boldsymbol{\theta}_{n+1} \leftarrow \texttt{fit}(\mathcal{D}_n^{\text{fit}})$
    4. $\delta \leftarrow \frac{1}{|\mathcal{B}|}\sum_{(s,a,r,s') \in \mathcal{B}} \big(q(s,a; \boldsymbol{\theta}_{n+1}) - q(s,a; \boldsymbol{\theta}_n)\big)^2$
    5. $n \leftarrow n + 1$
4. **until** $\delta < \varepsilon$ or $n \geq N$
5. **return** $\boldsymbol{\theta}_n$
```

The routine $\texttt{maximize}$ can be gradient ascent or L-BFGS for continuous
actions, or an integer-programming solver for structured discrete actions. This
nested solver gives accurate targets, but its cost scales with the number of
transitions and outer iterations: running a nonlinear program inside every
target evaluation across a replay buffer of $10^6$ transitions is infeasible,
and running it online creates unacceptable latency in high-frequency control.

## Amortizing the Maximization

Because $q^*$ is a fixed point of $\Bellman$ and the optimal decision rule is
$\pi^*(s) = \arg\max_{a \in \mathcal{A}(s)} q^*(s, a)$, the Bellman equation
can be written in terms of that policy directly:

$$
q^*(s, a) = r(s, a) + \gamma \int p(ds' \mid s, a)\, q^*\big(s', \pi^*(s')\big).
$$

Amortization replaces the repeated call to $\texttt{maximize}$ with a
parametric **deterministic policy** $\pi_{\boldsymbol{w}} : S \to \mathcal{A}$
whose forward pass approximates $\arg\max_a q(s, a; \boldsymbol{\theta})$. We
now maintain two coupled function approximators: a **critic**
$q(s, a; \boldsymbol{\theta})$ that estimates action values, and an **actor**
$\pi_{\boldsymbol{w}}(s)$ that supplies maximizing actions.

### Supervised Amortization from a Solver

One way to train $\pi_{\boldsymbol{w}}$ is to call $\texttt{maximize}$ only on
a small budget of states $\mathcal{B}_{\text{opt}} \subset \mathcal{B}$, record
the solver outputs $(s', a^*_{s'})$, and fit $\pi_{\boldsymbol{w}}$ by
supervised regression while using $\pi_{\boldsymbol{w}_n}(s')$ on the remaining
states.

```{prf:algorithm} Fitted Q-Iteration with Amortized Optimization
:label: fitted-q-iteration-amortized

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, transitions $\mathcal{B}$, subset for exact optimization $\mathcal{B}_{\text{opt}} \subset \mathcal{B}$, critic $q(s,a; \boldsymbol{\theta})$, actor $\pi_{\boldsymbol{w}}$, maximum iterations $N$, tolerance $\varepsilon > 0$

**Output:** Critic parameters $\boldsymbol{\theta}$, actor parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}_0$, $\boldsymbol{w}_0$
2. $n \leftarrow 0$
3. **repeat**
    1. $\mathcal{D}_q \leftarrow \emptyset$, $\mathcal{D}_\pi \leftarrow \emptyset$
    2. **for** each $(s,a,r,s') \in \mathcal{B}$ **do**
        1. **if** $s' \in \mathcal{B}_{\text{opt}}$ **then**
            1. $a^*_{s'} \leftarrow \texttt{maximize}\big(q(s', \cdot; \boldsymbol{\theta}_n)\big)$
            2. $\mathcal{D}_\pi \leftarrow \mathcal{D}_\pi \cup \{(s', a^*_{s'})\}$
        2. **else**
            1. $a^*_{s'} \leftarrow \pi_{\boldsymbol{w}_n}(s')$
        3. $y_{s,a} \leftarrow r + \gamma \, q(s', a^*_{s'}; \boldsymbol{\theta}_n)$
        4. $\mathcal{D}_q \leftarrow \mathcal{D}_q \cup \{((s,a), y_{s,a})\}$
    3. $\boldsymbol{\theta}_{n+1} \leftarrow \texttt{fit}(\mathcal{D}_q)$
    4. $\boldsymbol{w}_{n+1} \leftarrow \texttt{fit}(\mathcal{D}_\pi)$
    5. $\delta_q \leftarrow \frac{1}{|\mathcal{D}_q|}\sum_{((s,a),y) \in \mathcal{D}_q} \big(q(s,a; \boldsymbol{\theta}_{n+1}) - q(s,a; \boldsymbol{\theta}_n)\big)^2$
    6. $\delta_\pi \leftarrow \frac{1}{|\mathcal{D}_\pi|}\sum_{(s,a^*) \in \mathcal{D}_\pi} \|a^* - \pi_{\boldsymbol{w}_{n+1}}(s)\|^2$
    7. $n \leftarrow n + 1$
4. **until** $\max(\delta_q, \delta_\pi) < \varepsilon$ or $n \geq N$
5. **return** $\boldsymbol{\theta}_n$, $\boldsymbol{w}_n$
```

Supervised amortization cuts the number of solver calls, but it still requires
calling a numerical optimizer on $\mathcal{B}_{\text{opt}}$ at every outer
iteration because solver outputs computed for $\boldsymbol{\theta}_n$ grow
stale once the critic moves to $\boldsymbol{\theta}_{n+1}$.

### End-to-End Amortization via the Critic Gradient

When both the critic $q(s, a; \boldsymbol{\theta})$ and the actor
$\pi_{\boldsymbol{w}}(s)$ are differentiable with respect to continuous actions
and parameters, no inner solver is needed at all. Instead of imitating explicit
maximizers, we choose $\boldsymbol{w}$ to maximize the current critic averaged
over the empirical state distribution $\hat{P}_{\mathcal{B}}$:

$$
\max_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\Big[q\big(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta}\big)\Big].
$$ (eq:amortized-actor-obj)

Differentiating the composition $q(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta})$
by the chain rule gives the policy improvement direction

$$
\nabla_{\boldsymbol{w}} q\big(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta}\big)
= \nabla_a q(s, a; \boldsymbol{\theta})\Big|_{a = \pi_{\boldsymbol{w}}(s)} \cdot \nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}}(s).
$$ (eq:deterministic-actor-grad)

The first factor, $\nabla_a q(s, a; \boldsymbol{\theta})$, points toward higher
action values according to the critic; the Jacobian
$\nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}}(s)$ pulls that direction back
into actor parameter space. Automatic differentiation evaluates this product in
a single backward pass while holding the critic parameters $\boldsymbol{\theta}$
fixed.

## Neural Fitted Q-Iteration for Continuous Actions (NFQCA)

NFQCA {cite:p}`Hafner2011` plugs the amortized actor directly into batch
neural fitted Q-iteration ({prf:ref}`nfqi-explicit-inner` in
[Deep Q-Networks](fitted-q-iteration.md)). Two lines change. First, target
construction replaces $\max_{a'} q(s', a'; \boldsymbol{\theta}_n)$ with the
actor's action:

$$
y_{s,a} = r + \gamma \, q\big(s', \pi_{\boldsymbol{w}_n}(s'); \boldsymbol{\theta}_n\big).
$$

Second, each outer iteration runs two inner gradient loops: $K_q$ steps of
critic regression against the frozen targets, followed by $K_\pi$ steps of
gradient ascent on {eq}`eq:amortized-actor-obj` using the updated critic
$\boldsymbol{\theta}_{n+1}$.

```{prf:algorithm} Neural Fitted Q-Iteration with Continuous Actions (NFQCA)
:label: nfqca

**Input:** Dataset $\mathcal{D} = \{(s_i, a_i, r_i, s'_i)\}_{i=1}^N$, critic $q(s,a; \boldsymbol{\theta})$, actor $\pi_{\boldsymbol{w}}(s)$, discount $\gamma$, learning rates $\alpha_q, \alpha_\pi$, inner step budgets $K_q, K_\pi$

**Output:** Critic parameters $\boldsymbol{\theta}$, actor parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}_0$, $\boldsymbol{w}_0$
2. $n \leftarrow 0$
3. **repeat** $\quad$ // **Outer loop: evaluation and improvement**
    1. $\mathcal{D}_n^{\text{fit}} \leftarrow \emptyset$
    2. **for** each $(s,a,r,s') \in \mathcal{D}$ **do**
        1. $a' \leftarrow \pi_{\boldsymbol{w}_n}(s')$ $\quad$ // Actor replaces $\max_{a'}$
        2. $y_{s,a} \leftarrow r + \gamma \, q(s', a'; \boldsymbol{\theta}_n)$
        3. $\mathcal{D}_n^{\text{fit}} \leftarrow \mathcal{D}_n^{\text{fit}} \cup \{((s,a), y_{s,a})\}$
    3. **// Inner critic fit ($K_q$ warm-started gradient steps)**
    4. $\boldsymbol{\theta}_{n+1} \leftarrow \texttt{fit}_q(\mathcal{D}_n^{\text{fit}}, \boldsymbol{\theta}_n, K_q, \alpha_q)$
    5. **// Inner actor improvement ($K_\pi$ warm-started ascent steps on {eq}`eq:amortized-actor-obj`)**
    6. $\boldsymbol{w}_{n+1} \leftarrow \texttt{fit}_\pi(\mathcal{D}, \boldsymbol{w}_n, \boldsymbol{\theta}_{n+1}, K_\pi, \alpha_\pi)$
    7. $n \leftarrow n + 1$
4. **until** convergence or $n \geq n_{\max}$
5. **return** $\boldsymbol{\theta}_n$, $\boldsymbol{w}_n$
```

In NFQCA, the nested loop structure of fitted Q-iteration is intact: the outer
loop freezes both $\boldsymbol{\theta}_n$ and $\boldsymbol{w}_n$ to build
targets, and the inner loops fit the critic and then improve the actor. This is
approximate policy iteration with neural networks on a fixed dataset.

## Deep Deterministic Policy Gradient (DDPG)

Applying the exact flattening transformation that turned NFQI into DQN
([Deep Q-Networks](fitted-q-iteration.md#sec-fqi-flattening)) turns NFQCA into
DDPG {cite:p}`lillicrap2015continuous`. The fixed dataset $\mathcal{D}$ becomes
a sliding replay buffer $\mathcal{B}_t$ of capacity $B$, the inner loops are
flattened to one mini-batch step per environment interaction, and the frozen
outer parameters are stored in **two target networks**, one for the critic
($\boldsymbol{\theta}_{\text{target}}$) and one for the actor
($\boldsymbol{w}_{\text{target}}$).

### Exploration Noise for Deterministic Policies

A deterministic actor $\pi_{\boldsymbol{w}}(s)$ always outputs the same action
in a given state and does not explore on its own. DDPG perturbs the online
actor during data collection:

$$
a = \pi_{\boldsymbol{w}_t}(s) + \eta_t.
$$

The original DDPG paper generated $\eta_t$ from an Ornstein-Uhlenbeck process,
$\eta_{t+1} = \eta_t + \kappa(\mu - \eta_t)\Delta t + \sigma\sqrt{\Delta t}\,\epsilon_t$
with $\epsilon_t \sim \mathcal{N}(0, 1)$, to produce temporally correlated
perturbations for physical systems with inertia. Later work showed that
uncorrelated Gaussian noise $\eta_t \sim \mathcal{N}(0, \sigma^2 I)$ performs
similarly with fewer hyperparameters; the exploration mechanism is orthogonal
to the actor-critic update.

```{prf:algorithm} Deep Deterministic Policy Gradient (DDPG)
:label: ddpg

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, critic $q(s,a; \boldsymbol{\theta})$, actor $\pi_{\boldsymbol{w}}(s)$, learning rates $\alpha_q, \alpha_\pi$, target update frequency $K$ (or EMA rate $\tau$), replay buffer capacity $B$, mini-batch size $b$, exploration noise $\eta$

**Output:** Critic parameters $\boldsymbol{\theta}$, actor parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}_0$, $\boldsymbol{w}_0$ randomly
2. $\boldsymbol{\theta}_{\text{target}} \leftarrow \boldsymbol{\theta}_0$, $\boldsymbol{w}_{\text{target}} \leftarrow \boldsymbol{w}_0$
3. Initialize replay buffer $\mathcal{B}$ with capacity $B$
4. $t \leftarrow 0$
5. **while** training **do**
    1. Observe state $s$, execute $a \leftarrow \pi_{\boldsymbol{w}_t}(s) + \eta_t$, observe $r, s'$
    2. Store $(s,a,r,s')$ in $\mathcal{B}$, replacing oldest if full
    3. Sample mini-batch $\{(s_i,a_i,r_i,s_i')\}_{i=1}^b$ from $\mathcal{B}$
    4. **for** each sampled transition $(s_i,a_i,r_i,s_i')$ **do**
        1. $y_i \leftarrow r_i + \gamma \, q\big(s'_i, \pi_{\boldsymbol{w}_{\text{target}}}(s'_i); \boldsymbol{\theta}_{\text{target}}\big)$
    5. $\boldsymbol{\theta}_{t+1} \leftarrow \boldsymbol{\theta}_t - \alpha_q \nabla_{\boldsymbol{\theta}} \frac{1}{b}\sum_{i=1}^b \big(q(s_i,a_i;\boldsymbol{\theta}_t) - y_i\big)^2$
    6. $\boldsymbol{w}_{t+1} \leftarrow \boldsymbol{w}_t + \alpha_\pi \frac{1}{b}\sum_{i=1}^b \nabla_a q(s_i,a;\boldsymbol{\theta}_{t+1})\Big|_{a=\pi_{\boldsymbol{w}_t}(s_i)} \cdot \nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}_t}(s_i)$
    7. $t \leftarrow t + 1$
    8. **if** $t \bmod K = 0$ **then** $\quad$ // Or EMA at every step
        1. $\boldsymbol{\theta}_{\text{target}} \leftarrow \boldsymbol{\theta}_t$, $\quad \boldsymbol{w}_{\text{target}} \leftarrow \boldsymbol{w}_t$
6. **return** $\boldsymbol{\theta}_t$, $\boldsymbol{w}_t$
```

In the original DDPG implementation, the periodic copy in line 8 is replaced by
the exponential moving average (EMA) update of {prf:ref}`nfqi-flattened-ema`,
$\boldsymbol{\theta}_{\text{target}} \leftarrow \tau \boldsymbol{\theta}_t + (1-\tau)\boldsymbol{\theta}_{\text{target}}$
and $\boldsymbol{w}_{\text{target}} \leftarrow \tau \boldsymbol{w}_t + (1-\tau)\boldsymbol{w}_{\text{target}}$
at every step with small $\tau \in [10^{-3}, 10^{-2}]$. Writing the periodic
version first makes the parallel with DQN explicit: the online actor and critic
are the inner iterates, while the target actor and target critic hold the
outer-iteration boundary.

## Twin Delayed Deep Deterministic Policy Gradient (TD3)

DDPG removes the discrete $\max_{a'}$, yet overestimation bias still occurs.
Because the actor is trained by gradient ascent on the approximate critic
$q(s, a; \boldsymbol{\theta})$, it actively seeks actions where
$q(s, a; \boldsymbol{\theta})$ has positive approximation error. When those
inflated values enter the Bellman targets $y_i$, the error compounds across
updates and the actor collapses onto spurious peaks of the critic.

TD3 {cite:p}`fujimoto2018addressing` introduces three targeted modifications to
DDPG to control this feedback loop.

### Clipped Double Q-Learning: Pessimism Versus Decoupling

Recall from [Fitted Value Methods](monte-carlo-bellman-estimation.md#sec-mc-overestimation)
that Double Q-learning maintains two independent estimators
$\hat{\mu}^{(1)}(s,a) = \mu(s,a) + \varepsilon^{(1)}_a$ and
$\hat{\mu}^{(2)}(s,a) = \mu(s,a) + \varepsilon^{(2)}_a$. Selecting
$a^\star = \arg\max_a \{r(s,a) + \gamma \hat{\mu}^{(1)}(s,a)\}$ and evaluating
with $\hat{\mu}^{(2)}$ eliminates **evaluation bias** because
$\mathbb{E}[\varepsilon^{(2)}_{a^\star} \mid a^\star] = 0$, leaving only the
downward **selection bias** $\mathbb{E}[\mu(s, a^\star)] \le \max_a \mu(s,a)$.

In an actor-critic method, however, the online and target networks move slowly
and remain strongly correlated, so simply alternating them does not eliminate
overestimation. TD3 takes a deliberately pessimistic alternative. It trains
**twin critics** $q^A(s, a; \boldsymbol{\theta}^A)$ and
$q^B(s, a; \boldsymbol{\theta}^B)$ from different random initializations on the
same buffer, and takes the **minimum** of their target networks:

$$
y_i = r_i + \gamma \min\Big(q^A(s'_i, \tilde{a}_i; \boldsymbol{\theta}^A_{\text{target}}), \; q^B(s'_i, \tilde{a}_i; \boldsymbol{\theta}^B_{\text{target}})\Big).
$$ (eq:td3-target)

If $q^A$ and $q^B$ have zero-mean errors around $q^*$, Jensen's inequality for
the concave minimum gives $\mathbb{E}[\min(q^A, q^B)] \le q^*$. Double DQN aims
for an unbiased evaluation by decoupling selection from evaluation; TD3 aims
for a conservative lower bound so that the actor cannot exploit disagreement
between the critics. In actor-critic methods, mild underestimation is far safer
than overestimation because overestimated actions are immediately reinforced by
the policy gradient, whereas underestimated errors do not feed back into the
actor in the same destructive way.

### Target Policy Smoothing and Delayed Actor Updates

TD3 pairs the twin minimum with two further regularizers:

1. **Target policy smoothing.** Instead of evaluating the target critics at the
   single point $\pi_{\boldsymbol{w}_{\text{target}}}(s'_i)$, TD3 adds clipped
   Gaussian noise,
   $$
   \tilde{a}_i = \pi_{\boldsymbol{w}_{\text{target}}}(s'_i) + \operatorname{clip}(\varepsilon_i, -c, c), \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2 I),
   $$
   clipped to the valid action bounds. Averaging targets over a small
   neighborhood around $\pi_{\boldsymbol{w}_{\text{target}}}(s'_i)$ smooths
   sharp approximation peaks in the critic that a deterministic actor would
   otherwise exploit.

2. **Delayed policy updates.** The actor and all target networks update only
   once every $d$ critic steps (typically $d = 2$). In the two-level view of
   NFQCA, this corresponds to giving the inner critic fit a larger relative
   budget ($K_q > K_\pi$) so that critic errors settle before the actor
   differentiates through $q^A$.

```{prf:algorithm} Twin Delayed Deep Deterministic Policy Gradient (TD3)
:label: td3

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, twin critics $q^A(s,a; \boldsymbol{\theta}^A)$, $q^B(s,a; \boldsymbol{\theta}^B)$, actor $\pi_{\boldsymbol{w}}(s)$, learning rates $\alpha_q, \alpha_\pi$, buffer capacity $B$, mini-batch size $b$, policy delay $d$, EMA rate $\tau$, target noise $\sigma$, noise clip $c$, exploration noise $\sigma_{\text{explore}}$

**Output:** Critic parameters $\boldsymbol{\theta}^A, \boldsymbol{\theta}^B$, actor parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{\theta}^A_0$, $\boldsymbol{\theta}^B_0$, $\boldsymbol{w}_0$ randomly
2. $\boldsymbol{\theta}^A_{\text{target}} \leftarrow \boldsymbol{\theta}^A_0$, $\boldsymbol{\theta}^B_{\text{target}} \leftarrow \boldsymbol{\theta}^B_0$, $\boldsymbol{w}_{\text{target}} \leftarrow \boldsymbol{w}_0$
3. Initialize replay buffer $\mathcal{B}$ with capacity $B$
4. $t \leftarrow 0$
5. **while** training **do**
    1. Observe state $s$, execute $a \leftarrow \pi_{\boldsymbol{w}_t}(s) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \sigma_{\text{explore}}^2 I)$, observe $r, s'$
    2. Store $(s,a,r,s')$ in $\mathcal{B}$, replacing oldest if full
    3. Sample mini-batch $\{(s_i,a_i,r_i,s_i')\}_{i=1}^b$ from $\mathcal{B}$
    4. **for** each sampled transition $(s_i,a_i,r_i,s_i')$ **do**
        1. $\tilde{a}_i \leftarrow \pi_{\boldsymbol{w}_{\text{target}}}(s'_i) + \operatorname{clip}(\varepsilon_i, -c, c)$, $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I)$ $\quad$ // Target smoothing
        2. $y_i \leftarrow r_i + \gamma \min\big(q^A(s'_i, \tilde{a}_i; \boldsymbol{\theta}^A_{\text{target}}), \, q^B(s'_i, \tilde{a}_i; \boldsymbol{\theta}^B_{\text{target}})\big)$ $\quad$ // Clipped double Q
    5. $\boldsymbol{\theta}^A_{t+1} \leftarrow \boldsymbol{\theta}^A_t - \alpha_q \nabla_{\boldsymbol{\theta}^A} \frac{1}{b}\sum_{i=1}^b \big(q^A(s_i,a_i;\boldsymbol{\theta}^A_t) - y_i\big)^2$
    6. $\boldsymbol{\theta}^B_{t+1} \leftarrow \boldsymbol{\theta}^B_t - \alpha_q \nabla_{\boldsymbol{\theta}^B} \frac{1}{b}\sum_{i=1}^b \big(q^B(s_i,a_i;\boldsymbol{\theta}^B_t) - y_i\big)^2$
    7. $t \leftarrow t + 1$
    8. **if** $t \bmod d = 0$ **then** $\quad$ // Delayed actor and EMA target updates
        1. $\boldsymbol{w}_t \leftarrow \boldsymbol{w}_{t-1} + \alpha_\pi \frac{1}{b}\sum_{i=1}^b \nabla_a q^A(s_i,a;\boldsymbol{\theta}^A_t)\Big|_{a=\pi_{\boldsymbol{w}_{t-1}}(s_i)} \cdot \nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}_{t-1}}(s_i)$
        2. $\boldsymbol{\theta}^A_{\text{target}} \leftarrow \tau \boldsymbol{\theta}^A_t + (1-\tau)\boldsymbol{\theta}^A_{\text{target}}$
        3. $\boldsymbol{\theta}^B_{\text{target}} \leftarrow \tau \boldsymbol{\theta}^B_t + (1-\tau)\boldsymbol{\theta}^B_{\text{target}}$
        4. $\boldsymbol{w}_{\text{target}} \leftarrow \tau \boldsymbol{w}_t + (1-\tau)\boldsymbol{w}_{\text{target}}$
    9. **else**
        1. $\boldsymbol{w}_t \leftarrow \boldsymbol{w}_{t-1}$
6. **return** $\boldsymbol{\theta}^A_t$, $\boldsymbol{\theta}^B_t$, $\boldsymbol{w}_t$
```

## Extending the Fitted Q-Iteration Design Space

Placing NFQCA, DDPG, and TD3 alongside the discrete-action methods of the
[previous chapter](fitted-q-iteration.md#sec-fqi-design-space) shows that
continuous-action actor-critic methods are not a separate family. They keep the
same buffer, empirical risk fit, and target-network machinery, adding an actor
axis to replace the intractable $\max_{a'}$.

| **Algorithm** | **Action space** | **Target $g(s,a,r,s')$** | **Inner budget / sync** | **Data** | **Bias / stability fix** |
|:--------------|:-----------------|:-------------------------|:------------------------|:---------|:-------------------------|
| FQI / NFQI | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_n)$ | Full fit ($K=\infty$) | Fixed batch | Frozen targets per outer iter |
| Q-learning | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_t)$ | $K=1$ (no target net) | $B=1$ | Tabular ODE contraction |
| DQN | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_{\text{target}})$ | Hard copy every $K$ | Replay buffer | Target net + large buffer |
| Double DQN | Discrete | $q(s', a^*_{\text{online}}; \boldsymbol{\theta}_{\text{target}})$ | Hard copy every $K$ | Replay buffer | Decoupled selection/eval |
| NFQCA | Continuous | $q(s', \pi_{\boldsymbol{w}_n}(s'); \boldsymbol{\theta}_n)$ | $K_q, K_\pi$ per outer iter | Fixed batch | Amortized actor |
| DDPG | Continuous | $q(s', \pi_{\boldsymbol{w}_{\text{target}}}(s'); \boldsymbol{\theta}_{\text{target}})$ | Hard copy / EMA $(\boldsymbol{\theta}, \boldsymbol{w})$ | Replay buffer | Actor + critic target nets |
| TD3 | Continuous | $\min_{j \in \{A,B\}} q^j(s', \tilde{a}; \boldsymbol{\theta}^j_{\text{target}})$ | Delayed actor ($d$), EMA | Replay buffer | Twin min + target smoothing |

## Summary and Outlook

Continuous actions turn the maximization inside every fitted Q target into a
nonlinear program. Amortizing that maximization with a deterministic actor
$\pi_{\boldsymbol{w}}(s)$ trained by backpropagation through the critic
preserves the two-level fitted Q-iteration template across NFQCA (batch), DDPG
(online with replay buffers and dual target networks), and TD3 (twin-critic
pessimism, target smoothing, and delayed actor updates).

All three algorithms differentiate a deterministic actor through a learned
critic. When policies are stochastic, or when actions are discrete and no
differentiable path through the action exists, differentiating an expectation
requires dedicated stochastic gradient estimators. The
[next chapter](gradient-estimation.md) develops the two standard tools,
likelihood-ratio (score-function) and reparameterization estimators, before we
apply them to entropy-regularized and direct policy optimization.

## Exercises

:::{exercise} What is amortized?
:label: ex-amortization-check-1

In continuous-action control, what repeated computation is replaced by a learned actor?
:::

:::{solution} ex-amortization-check-1
:class: dropdown

The actor replaces solving $\arg\max_{a \in \mathcal{A}} q(s, a; \boldsymbol{\theta})$ anew at every target evaluation and deployment step with a single learned forward pass $\pi_{\boldsymbol{w}}(s)$.
:::

:::{exercise} DDPG and TD3 targets on one transition
:label: ex-amortization-td3-target

A transition has $r = 1.0$, next state $s'$, and $\gamma = 0.9$. At the
smoothed target action $\tilde{a} = \pi_{\boldsymbol{w}_{\text{target}}}(s') + \text{clip}(\varepsilon, -c, c)$,
twin target critics predict $q^A_{\text{target}}(s', \tilde{a}) = 4.6$ and
$q^B_{\text{target}}(s', \tilde{a}) = 3.8$, while the true value is $4.0$.

1. Compute the DDPG target (using $q^A_{\text{target}}$ alone, without smoothing) assuming $q^A_{\text{target}}(s', \pi_{\boldsymbol{w}_{\text{target}}}(s')) = 4.6$, and the TD3 target.
2. Compare the errors of both targets relative to the true backup $1.0 + 0.9 \times 4.0 = 4.60$.
3. Why does TD3 prefer the sign of its error over the sign of DDPG's error?
:::

:::{solution} ex-amortization-td3-target
:class: dropdown

1. DDPG target: $1.0 + 0.9 \times 4.6 = 5.14$. TD3 target: $1.0 + 0.9 \times \min(4.6, 3.8) = 4.42$.
2. DDPG overestimates the true backup ($4.60$) by $+0.54$; TD3 underestimates it by $-0.18$.
3. Because the actor performs gradient ascent on $q^A(s, \pi_{\boldsymbol{w}}(s))$, positive errors are actively sought out and amplified through subsequent Bellman backups. Underestimation does not create that self-reinforcing exploitation loop.
:::

:::{exercise} Delayed updates in the two-level view
:label: ex-amortization-delay

Explain TD3's delayed policy update ($d > 1$) using the nested two-level
structure of NFQCA ({prf:ref}`nfqca`). What happens when $d$ is too small
versus very large?
:::

:::{solution} ex-amortization-delay
:class: dropdown

In NFQCA, each outer iteration runs $K_q$ critic steps before updating the actor so that the critic reflects the current targets before supplying $\nabla_a q$ to the actor. Delaying actor updates by $d$ steps in TD3 increases the ratio of critic steps per actor update. If $d$ is too small (e.g., $d = 1$ with a fast actor learning rate), the actor chases noisy, unconverged critic gradients. If $d$ is very large, policy improvement stalls even after the critic has already converged on the current policy's data.
:::

:::{exercise} Why DDPG needs a differentiable critic
:label: ex-amortization-diff

Suppose the critic $q(s, a; \boldsymbol{\theta})$ is a random forest (as in
tree-based FQI) instead of a neural network, while the action space is
continuous. Does the actor update {eq}`eq:deterministic-actor-grad` still work?
What remains available from this chapter?
:::

:::{solution} ex-amortization-diff
:class: dropdown

No. A tree ensemble is piecewise constant in $a$, so $\nabla_a q(s, a; \boldsymbol{\theta})$ is zero almost everywhere and undefined at split boundaries; backpropagation through the critic produces no useful policy gradient. Explicit numerical search ({prf:ref}`fitted-q-iteration-explicit`) or supervised amortization ({prf:ref}`fitted-q-iteration-amortized`) using a derivative-free optimizer over $\mathcal{A}$ remains available, or one must switch to a gradient estimator that does not differentiate through $q$ with respect to $a$ (the topic of the next chapter).
:::
