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
learning around a buffer $\mathcal{B}_t$, a target map $g$, and an inner fit
budget $K$. Every algorithm in that table computes $\max_{a' \in \mathcal{A}}
q(s', a'; \boldsymbol{\theta})$ by enumeration. When actions are continuous
($\mathcal{A} \subset \mathbb{R}^m$), enumeration is impossible: every Bellman
target and every greedy decision becomes a nonlinear optimization problem.

**Amortized action optimization** moves that repeated search into training by
learning a parametric **actor** $\pi_{\boldsymbol{w}}(s) \approx \arg\max_a
q(s, a; \boldsymbol{\theta})$, turning target evaluation and deployment into
a single forward pass. Plugging this actor into the fitted Q-iteration template
produces NFQCA (batch), DDPG (online with replay and dual target networks), and
TD3 (twin critics, target smoothing, and delayed actor updates).

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Explain why continuous action spaces break fitted Q-iteration's target computation and how an actor amortizes $\arg\max_a q(s, a)$
- Derive the deterministic actor gradient by differentiating through a critic
- Place NFQCA, DDPG, and TD3 in the fitted Q-iteration design space
- Contrast Double DQN's decoupled evaluation with TD3's pessimistic twin minimum, target smoothing, and delayed actor updates

**Prerequisites:** flattened fitted Q-iteration, target networks, EMA updates, and maximization bias ([Deep Q-Networks](fitted-q-iteration.md), [Fitted Value Methods](monte-carlo-bellman-estimation.md)).
::::

## From Explicit Search to Differentiable Amortization

In fitted Q-iteration on a dataset $\mathcal{B}$, handling continuous actions
explicitly requires calling a numerical solver (such as L-BFGS or an integer
program for structured discrete actions) inside every target:
$y_{s,a} = r + \gamma \, \texttt{maximize}(q(s', \cdot; \boldsymbol{\theta}_n))$.
Running a nonlinear program across millions of replay transitions and at every
deployment step is computationally prohibitive. One partial fix is to run the
solver on a small subset of states and fit $\pi_{\boldsymbol{w}}$ to those
optimal actions by supervised regression, but the solver targets become stale
every time $\boldsymbol{\theta}_n$ updates.

When both the **critic** $q(s, a; \boldsymbol{\theta})$ and the deterministic
**actor** $\pi_{\boldsymbol{w}} : S \to \mathcal{A}$ are differentiable, no
inner solver is needed. Using the identity $q^*(s, a) = r(s, a) + \gamma
\mathbb{E}[q^*(s', \pi^*(s'))]$, we replace $\max_{a'}$ in every target by
$\pi_{\boldsymbol{w}}(s')$ and train $\boldsymbol{w}$ directly to maximize the
current critic over the buffer's state distribution $\hat{P}_{\mathcal{B}}$:

$$
\max_{\boldsymbol{w}} \; \mathbb{E}_{s \sim \hat{P}_{\mathcal{B}}}\Big[q\big(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta}\big)\Big].
$$ (eq:amortized-actor-obj)

By the chain rule, backpropagation through the composition gives the actor
ascent direction while holding $\boldsymbol{\theta}$ fixed:

$$
\nabla_{\boldsymbol{w}} q\big(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta}\big)
= \nabla_a q(s, a; \boldsymbol{\theta})\Big|_{a = \pi_{\boldsymbol{w}}(s)} \cdot \nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}}(s).
$$ (eq:deterministic-actor-grad)

## NFQCA: Batch Fitted Q-Iteration with an Actor

**Neural Fitted Q-Iteration for Continuous Actions (NFQCA)**
{cite:p}`Hafner2011` extends batch NFQI ({prf:ref}`nfqi-explicit-inner`) with
two changes: Bellman targets replace $\max_{a'}$ with $\pi_{\boldsymbol{w}_n}(s')$,
and each outer iteration adds an inner loop of $K_\pi$ ascent steps on
{eq}`eq:amortized-actor-obj` after the $K_q$ critic steps.

```{prf:algorithm} Neural Fitted Q-Iteration with Continuous Actions (NFQCA)
:label: nfqca

**Input:** Dataset $\mathcal{D}$, critic $q(s,a; \boldsymbol{\theta})$, actor $\pi_{\boldsymbol{w}}(s)$, discount $\gamma$, learning rates $\alpha_q, \alpha_\pi$, inner budgets $K_q, K_\pi$

**Output:** Critic parameters $\boldsymbol{\theta}_n$, actor parameters $\boldsymbol{w}_n$

1. Initialize $\boldsymbol{\theta}_0$, $\boldsymbol{w}_0$; $n \leftarrow 0$
2. **repeat** $\quad$ // **Outer loop (evaluation and improvement)**
    1. Build targets $y_i \leftarrow r_i + \gamma \, q\big(s'_i, \pi_{\boldsymbol{w}_n}(s'_i); \boldsymbol{\theta}_n\big)$ for all $(s_i,a_i,r_i,s'_i) \in \mathcal{D}$
    2. **Critic fit:** run $K_q$ warm-started steps from $\boldsymbol{\theta}_n$ on $\sum_i (q(s_i,a_i;\boldsymbol{\theta}) - y_i)^2 \to \boldsymbol{\theta}_{n+1}$
    3. **Actor improvement:** run $K_\pi$ warm-started ascent steps from $\boldsymbol{w}_n$ on $\sum_i q(s_i, \pi_{\boldsymbol{w}}(s_i); \boldsymbol{\theta}_{n+1}) \to \boldsymbol{w}_{n+1}$
    4. $n \leftarrow n + 1$
3. **until** convergence or $n \geq n_{\max}$
4. **return** $\boldsymbol{\theta}_n$, $\boldsymbol{w}_n$
```

## DDPG: Flattening NFQCA Online

Applying the same flattening transformation that turned NFQI into DQN
([Deep Q-Networks](fitted-q-iteration.md#sec-fqi-flattening)) turns NFQCA into
**Deep Deterministic Policy Gradient (DDPG)** {cite:p}`lillicrap2015continuous`.
Compared to {prf:ref}`dqn`, three items change:

1. **Exploration noise:** Because $\pi_{\boldsymbol{w}}(s)$ is deterministic,
   data collection perturbs actions via $a = \pi_{\boldsymbol{w}_t}(s) + \eta_t$
   (Ornstein-Uhlenbeck noise in the original paper, or simpler uncorrelated
   Gaussian noise $\eta_t \sim \mathcal{N}(0, \sigma^2 I)$).
2. **Dual target networks:** Both the critic and the actor maintain target
   copies $(\boldsymbol{\theta}_{\text{target}}, \boldsymbol{w}_{\text{target}})$
   updated by EMA at rate $\tau \in [10^{-3}, 10^{-2}]$, giving the target
   $y_i = r_i + \gamma \, q(s'_i, \pi_{\boldsymbol{w}_{\text{target}}}(s'_i); \boldsymbol{\theta}_{\text{target}})$.
3. **Online actor step:** After each mini-batch critic step, the actor takes one
   gradient ascent step using {eq}`eq:deterministic-actor-grad` averaged over
   the mini-batch states.

## TD3: Controlling Critic Exploitation

Even without a discrete $\max_{a'}$, DDPG suffers from overestimation: gradient
ascent on $q(s, \pi_{\boldsymbol{w}}(s); \boldsymbol{\theta})$ steers the actor
directly toward actions where the critic has positive approximation error, and
bootstrapping amplifies those errors across updates.

**Twin Delayed DDPG (TD3)** {cite:p}`fujimoto2018addressing` adds three fixes:

1. **Clipped double Q-learning (pessimistic twin critics).** Recall from
   [Fitted Value Methods](monte-carlo-bellman-estimation.md#sec-mc-overestimation)
   that decoupling selection and evaluation eliminates evaluation bias while
   leaving downward selection bias ($\mathbb{E}[\mu(s, a^\star)] \le \max_a \mu(s, a)$).
   Because online and target networks remain correlated in actor-critic
   training, TD3 instead trains twin critics $q^A, q^B$ from different
   initializations and takes their target **minimum**:
   $$
   y_i = r_i + \gamma \min\Big(q^A(s'_i, \tilde{a}_i; \boldsymbol{\theta}^A_{\text{target}}), \; q^B(s'_i, \tilde{a}_i; \boldsymbol{\theta}^B_{\text{target}})\Big).
   $$ (eq:td3-target)
   By Jensen's inequality for the concave minimum, $\mathbb{E}[\min(q^A, q^B)]
   \le q^*$. Unlike Double DQN (which aims for unbiased evaluation), TD3
   deliberately prefers mild underestimation so the actor cannot exploit
   spurious critic peaks.
2. **Target policy smoothing.** Evaluating target critics at perturbed actions
   $\tilde{a}_i = \pi_{\boldsymbol{w}_{\text{target}}}(s'_i) +
   \operatorname{clip}(\varepsilon_i, -c, c)$ with $\varepsilon_i \sim
   \mathcal{N}(0, \sigma^2 I)$ (clipped to action bounds) averages out narrow
   error spikes in the critic.
3. **Delayed policy updates.** The actor and EMA target networks update only
   every $d$ critic steps (typically $d = 2$), matching a larger relative inner
   critic budget ($K_q > K_\pi$) in {prf:ref}`nfqca` so critic errors settle
   before supplying $\nabla_a q$ to the actor. A larger critic learning rate
   serves the same purpose: in two-timescale stochastic approximation
   {cite:p}`konda2002thesis`, the ratio $\alpha_\pi / \alpha_q$ tends to zero, so
   that the critic tracks the value of a slowly changing actor.

```{prf:algorithm} Twin Delayed Deep Deterministic Policy Gradient (TD3)
:label: td3

**Input:** MDP $(S, \mathcal{A}, P, R, \gamma)$, twin critics $q^A(\cdot;\boldsymbol{\theta}^A)$, $q^B(\cdot;\boldsymbol{\theta}^B)$, actor $\pi_{\boldsymbol{w}}$, learning rates $\alpha_q, \alpha_\pi$, buffer capacity $B$, mini-batch size $b$, delay $d$, EMA rate $\tau$, noise scales $\sigma, c, \sigma_{\text{explore}}$

**Output:** Critic parameters $\boldsymbol{\theta}^A_t, \boldsymbol{\theta}^B_t$, actor parameters $\boldsymbol{w}_t$

1. Initialize $\boldsymbol{\theta}^A_0, \boldsymbol{\theta}^B_0, \boldsymbol{w}_0$; copy targets $\boldsymbol{\theta}^A_{\text{target}}, \boldsymbol{\theta}^B_{\text{target}}, \boldsymbol{w}_{\text{target}}$; empty buffer $\mathcal{B}$; $t \leftarrow 0$
2. **while** training **do**
    1. Execute $a \leftarrow \pi_{\boldsymbol{w}_t}(s) + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, \sigma_{\text{explore}}^2 I)$), observe $r, s'$, store $(s,a,r,s')$ in $\mathcal{B}$
    2. Sample mini-batch $\{(s_i,a_i,r_i,s'_i)\}_{i=1}^b$ from $\mathcal{B}$
    3. Target smoothing: $\tilde{a}_i \leftarrow \pi_{\boldsymbol{w}_{\text{target}}}(s'_i) + \operatorname{clip}(\varepsilon_i, -c, c)$, $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I)$
    4. Clipped double-Q target: $y_i \leftarrow r_i + \gamma \min_{j \in \{A, B\}} q^j(s'_i, \tilde{a}_i; \boldsymbol{\theta}^j_{\text{target}})$
    5. Critic updates ($j \in \{A, B\}$): $\boldsymbol{\theta}^j_{t+1} \leftarrow \boldsymbol{\theta}^j_t - \alpha_q \nabla_{\boldsymbol{\theta}^j} \frac{1}{b}\sum_{i=1}^b \big(q^j(s_i,a_i;\boldsymbol{\theta}^j_t) - y_i\big)^2$
    6. $t \leftarrow t + 1$
    7. **if** $t \bmod d = 0$ **then** $\quad$ // Delayed actor and EMA target updates
        1. $\boldsymbol{w}_t \leftarrow \boldsymbol{w}_{t-1} + \alpha_\pi \frac{1}{b}\sum_{i=1}^b \nabla_a q^A(s_i,a;\boldsymbol{\theta}^A_t)\big|_{a=\pi_{\boldsymbol{w}_{t-1}}(s_i)} \cdot \nabla_{\boldsymbol{w}} \pi_{\boldsymbol{w}_{t-1}}(s_i)$
        2. EMA sync: $\boldsymbol{\theta}^j_{\text{target}} \leftarrow \tau \boldsymbol{\theta}^j_t + (1-\tau)\boldsymbol{\theta}^j_{\text{target}}$ ($j \in \{A, B\}$), $\;\boldsymbol{w}_{\text{target}} \leftarrow \tau \boldsymbol{w}_t + (1-\tau)\boldsymbol{w}_{\text{target}}$
    8. **else** $\boldsymbol{w}_t \leftarrow \boldsymbol{w}_{t-1}$
3. **return** $\boldsymbol{\theta}^A_t, \boldsymbol{\theta}^B_t, \boldsymbol{w}_t$
```

Setting a single critic ($q^A$ only), $\sigma = 0$, and $d = 1$ in
{prf:ref}`td3` recovers DDPG directly.

## The Unified Fitted Q-Iteration Menu

Continuous-action actor-critic methods sit inside the same fitted Q-iteration
design space as the discrete methods of the
[previous chapter](fitted-q-iteration.md#sec-fqi-design-space), adding an actor
axis to replace $\max_{a'}$.

| **Algorithm** | **Actions** | **Target $g(s,a,r,s')$** | **Inner budget / sync** | **Data** | **Bias / stability fix** |
|:--------------|:------------|:-------------------------|:------------------------|:---------|:-------------------------|
| FQI / NFQI | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_n)$ | Full ($K = \infty$) | Fixed batch | Frozen targets per outer iter |
| Q-learning | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_t)$ | $K = 1$ (no target net) | $B = 1$ | Tabular ODE contraction |
| DQN | Discrete | $\max_{a'} q(s',a';\boldsymbol{\theta}_{\text{target}})$ | Hard copy every $K$ | Replay buffer | Target net + large buffer |
| Double DQN | Discrete | $q(s', a^*_{\text{online}}; \boldsymbol{\theta}_{\text{target}})$ | Hard copy every $K$ | Replay buffer | Decoupled selection/eval |
| NFQCA | Continuous | $q(s', \pi_{\boldsymbol{w}_n}(s'); \boldsymbol{\theta}_n)$ | $K_q, K_\pi$ per outer iter | Fixed batch | Amortized actor |
| DDPG | Continuous | $q(s', \pi_{\boldsymbol{w}_{\text{target}}}(s'); \boldsymbol{\theta}_{\text{target}})$ | EMA $(\boldsymbol{\theta}, \boldsymbol{w})$ | Replay buffer | Dual target nets |
| TD3 | Continuous | $\min_{j \in \{A,B\}} q^j(s', \tilde{a}; \boldsymbol{\theta}^j_{\text{target}})$ | Delayed actor ($d$), EMA | Replay buffer | Twin min + target smoothing |

## Summary and Outlook

Amortizing $\arg\max_a q(s, a)$ into a differentiable actor $\pi_{\boldsymbol{w}}(s)$
carries fitted Q-iteration into continuous action spaces across NFQCA, DDPG,
and TD3. All three rely on differentiating a deterministic policy through a
differentiable critic. When policies are stochastic or actions are discrete,
differentiating expectations requires the stochastic gradient estimators of the
[next chapter](gradient-estimation.md).

## Exercises

:::{exercise} What is amortized?
:label: ex-amortization-check-1

In continuous-action control, what repeated computation is replaced by a learned actor?
:::

:::{solution} ex-amortization-check-1
:class: dropdown

Solving $\arg\max_{a \in \mathcal{A}} q(s, a; \boldsymbol{\theta})$ anew at every Bellman target evaluation and every deployment decision is replaced by a single forward pass $\pi_{\boldsymbol{w}}(s)$.
:::

:::{exercise} DDPG and TD3 targets on one transition
:label: ex-amortization-td3-target

A transition has $r = 1.0$, next state $s'$, and $\gamma = 0.9$. At the target
action, twin critics predict $q^A_{\text{target}} = 4.6$ and
$q^B_{\text{target}} = 3.8$, while the true value is $4.0$. Compute the DDPG
target (using $q^A_{\text{target}}$ alone) and the TD3 target, compare their
errors relative to $4.60$, and explain why TD3 prefers the sign of its error.
:::

:::{solution} ex-amortization-td3-target
:class: dropdown

DDPG gives $1.0 + 0.9(4.6) = 5.14$ (error $+0.54$); TD3 gives
$1.0 + 0.9 \min(4.6, 3.8) = 4.42$ (error $-0.18$). Positive errors are
actively exploited by actor gradient ascent on $q^A$ and compounded by
bootstrapping, whereas mild underestimation does not trigger that feedback
loop.
:::

:::{exercise} Delayed updates and non-differentiable critics
:label: ex-amortization-delay

1. Explain TD3's delayed policy update ($d > 1$) in terms of NFQCA's inner budgets $K_q$ and $K_\pi$.
2. Why does the actor gradient {eq}`eq:deterministic-actor-grad` fail if the critic is a tree ensemble?
:::

:::{solution} ex-amortization-delay
:class: dropdown

1. Updating the actor every $d$ critic steps increases the ratio $K_q / K_\pi$, letting critic errors settle before the actor follows $\nabla_a q$.
2. A tree ensemble is piecewise constant in $a$, so $\nabla_a q$ is zero almost everywhere and undefined at splits; backpropagation yields no policy gradient.
:::
