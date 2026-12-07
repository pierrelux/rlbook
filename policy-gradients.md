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

# Policy Gradients and Actor-Critic

The previous chapters derived policies from Q-functions, soft Bellman targets,
or path-consistency residuals. Direct policy optimization instead differentiates
expected return $J(\boldsymbol{w})$ with respect to the policy parameters
$\boldsymbol{w}$ without differentiating the environment dynamics.

Applying the score-function estimator of
[Gradient Estimation](gradient-estimation.md) to trajectories gives REINFORCE.
Because raw trajectory gradients have high variance, we reduce variance in
stages: causality, state-dependent baselines, generalized advantage estimation
(GAE), and clipped importance-weighted surrogates (PPO). We then derive the
discounted Policy Gradient Theorem via the Implicit Function Theorem, connect
it to two-timescale actor-critic methods, and close with pathwise Stochastic
Value Gradients (SVG).

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Derive REINFORCE from the trajectory score-function estimator and explain why transition dynamics drop out
- Reduce policy-gradient variance via reward-to-go, state-dependent baselines, and generalized advantage estimation (GAE)
- Interpret the surrogate loss and derive the clipped importance-sampling objective of PPO
- Derive the discounted Policy Gradient Theorem via the Implicit Function Theorem and interpret normalized discounted state visitation
- Contrast score-function policy gradients with pathwise Stochastic Value Gradients ($\text{SVG}(0)$ through $\text{SVG}(\infty)$)

**Prerequisites:** score-function and reparameterization estimators ([Gradient Estimation](gradient-estimation.md)), Neumann series and discounted MDPs ([Infinite-Horizon MDPs](infinite-horizon-mdps.md)), and the Implicit Function Theorem.
::::

## REINFORCE and Baselines

Let $G(\tau) \equiv \sum_{t=0}^T r(s_t, a_t)$ be the undiscounted return of a
trajectory $\tau = (s_0, a_0, \ldots, s_T, a_T)$, and maximize
$J(\boldsymbol{w}) = \mathbb{E}_{\tau \sim p(\tau; \boldsymbol{w})}[G(\tau)]$.
Because the trajectory density factorizes as

$$
p(\tau; \boldsymbol{w}) = p(s_0)\prod_{t=0}^T \pi_{\boldsymbol{w}}(a_t \mid s_t)\,p(s_{t+1} \mid s_t, a_t),
$$

taking logs drops all dynamics terms. Applying the score-function estimator
({eq}`eq:score-function-estimator`) gives

$$
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
= \mathbb{E}_{\tau}\left[G(\tau)\sum_{t=0}^T \nabla_{\boldsymbol{w}}\log \pi_{\boldsymbol{w}}(a_t \mid s_t)\right].
$$

This requires only differentiating $\log \pi_{\boldsymbol{w}}(a \mid s)$ and
works for discrete or continuous actions without a model.

Every policy satisfies the **zero-mean score identity**:

$$
\mathbb{E}_{a_t \sim \pi_{\boldsymbol{w}}(\cdot \mid s_t)}\big[\nabla_{\boldsymbol{w}}\log \pi_{\boldsymbol{w}}(a_t \mid s_t)\big]
= \int \nabla_{\boldsymbol{w}}\pi_{\boldsymbol{w}}(a_t \mid s_t)\,da_t
= \nabla_{\boldsymbol{w}} 1 = 0.
$$ (eq:score-function-zero-mean)

Because past rewards $r_k$ ($k < t$) are determined before $a_t$ is sampled,
conditioning on the history up to $s_t$ sends their cross-terms to zero:
$\mathbb{E}[\nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\sum_{k=0}^{t-1} r_k] = 0$.
Dropping past rewards leaves only the **reward-to-go** $G_t = \sum_{k=t}^T r_k$,
which lowers variance without introducing bias:

$$
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
= \mathbb{E}_{\tau}\left[\sum_{t=0}^T \nabla_{\boldsymbol{w}}\log \pi_{\boldsymbol{w}}(a_t \mid s_t)\, G_t\right].
$$

```{prf:algorithm} REINFORCE
:label: reinforce

**Input:** Policy $\pi_{\boldsymbol{w}}(a \mid s)$, learning rate $\alpha$, episodes $N$, horizon $T$

**Output:** Updated parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{w}$
2. **for** episode $= 1, \ldots, N$ **do**
    1. Roll out $\tau = (s_0, a_0, r_0, \ldots, s_T, a_T, r_T)$ using $\pi_{\boldsymbol{w}}$
    2. Compute returns $G_t = \sum_{k=t}^T r_k$ for $t = 0, \ldots, T$
    3. Update $\boldsymbol{w} \leftarrow \boldsymbol{w} + \alpha \sum_{t=0}^T \nabla_{\boldsymbol{w}}\log \pi_{\boldsymbol{w}}(a_t \mid s_t)\, G_t$
3. **return** $\boldsymbol{w}$
```

In automatic differentiation frameworks, this update is written as minimizing a
**surrogate loss** $L_{\text{surr}}(\boldsymbol{w}) = -\sum_{t=0}^T \log \pi_{\boldsymbol{w}}(a_t \mid s_t)\, G_t$
with $G_t$ detached from the computation graph. Note that $L_{\text{surr}}$ is
not the expected return $J(\boldsymbol{w})$: its scalar value has no direct
meaning, and its gradient is valid only at the parameters $\boldsymbol{w}$ that
collected the trajectory.

To reduce variance further, recall that for any estimator $Z$ and zero-mean
control variate $C$, $Z_{\text{cv}} = Z - \alpha C$ remains unbiased with
variance $\operatorname{Var}(Z) + \alpha^2 \operatorname{Var}(C) - 2\alpha\operatorname{Cov}(Z, C)$,
minimized at $\alpha^* = \operatorname{Cov}(Z, C)/\operatorname{Var}(C)$.

At timestep $t$, let $Z_t = \nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\, G_t$
and choose $C_t = \nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\, b(s_t)$
for any state-dependent **baseline** $b(s_t)$. By {eq}`eq:score-function-zero-mean`,
$\mathbb{E}[C_t \mid s_t] = 0$, so subtracting $b(s_t)$ introduces no bias:

$$
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
= \mathbb{E}_{\tau}\left[\sum_{t=0}^T \nabla_{\boldsymbol{w}}\log \pi_{\boldsymbol{w}}(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\right].
$$

Minimizing the trace of the gradient covariance with respect to $b(s_t)$ yields
the variance-minimizing baseline {cite}`greensmith2004variance,peters2008reinforcement`

$$
b^*(s_t) = \frac{\mathbb{E}_{a_t \mid s_t}\big[\|\nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\|^2 G_t\big]}{\mathbb{E}_{a_t \mid s_t}\big[\|\nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\|^2\big]}.
$$

Treating the score norm as approximately constant across actions recovers the
standard choice $b(s_t) = v^{\pi_{\boldsymbol{w}}}(s_t)$, learned by regressing
a parametric value function $v(s; \boldsymbol{\theta})$ onto sampled returns
(policy evaluation for the *current* policy $\pi_{\boldsymbol{w}}$, rather than
$v^*$). Replacing $G_t$ in {prf:ref}`reinforce` with $G_t - v(s_t; \boldsymbol{\theta})$
gives REINFORCE with a baseline, where $G_t - v(s_t; \boldsymbol{\theta})$ is a
Monte Carlo estimate of the **advantage** $A^{\pi}(s_t, a_t) = q^{\pi}(s_t, a_t) - v^{\pi}(s_t)$.

A learned value function is not the only baseline. When several trajectories
can be sampled from the same start state, the returns of the other samples
provide one. A language model fine-tuned with reinforcement learning is the
main current example. Its policy $\pi_{\boldsymbol{w}}(a_t \mid s_t)$ is the
next-token distribution, the state $s_t$ is the prompt followed by the tokens
generated so far, and the dynamics are deterministic: they append the chosen
token $a_t$ to $s_t$. The reward $r(s_T)$ arrives only when the response ends,
so every reward-to-go $G_t$ equals $r(s_T)$. For one prompt, draw $K \ge 2$
responses $\tau_1, \ldots, \tau_K$ with rewards $R_1, \ldots, R_K$. The
**leave-one-out** baseline for response $i$ averages the other rewards,

$$
b_i = \frac{1}{K-1}\sum_{j \neq i} R_j,
$$

and the estimator $\frac{1}{K}\sum_{i}(R_i - b_i)\sum_t \nabla_{\boldsymbol{w}}
\log \pi_{\boldsymbol{w}}(a_{i,t} \mid s_{i,t})$ is unbiased, because $b_i$ is
independent of $\tau_i$ given the prompt {cite}`kool2019buy,ahmadian2024back`.
This is RLOO (REINFORCE leave-one-out). Group relative policy optimization
(GRPO) {cite}`shao2024deepseekmath` instead subtracts the mean of all $K$
rewards, including $R_i$, and divides by their sample standard deviation; it
then plugs this group-normalized advantage into the clipped PPO surrogate
derived below. Subtracting the mean of all $K$ rewards gives $(K-1)/K$ times
the RLOO advantage, so it changes only the scale. Dividing by the sample
standard deviation, which depends on $R_i$, makes the GRPO estimate biased.
Neither method trains a critic.

## Generalized Advantage Estimation

Monte Carlo returns $G_t$ still suffer from high variance over long horizons
and ignore the value predictions $v(s_{t+1}), v(s_{t+2}), \ldots$ at future
states. Reintroducing a discount factor $\gamma \in (0, 1]$ into the return
$G_t = \sum_{l=0}^{T-t} \gamma^l r_{t+l}$ and defining the one-step **TD
residual** $\delta_t = r_t + \gamma v(s_{t+1}) - v(s_t)$, telescoping
$G_t - v(s_t) = \delta_t + \gamma(G_{t+1} - v(s_{t+1}))$ yields the exact
identity

$$
G_t - v(s_t) = \sum_{l=0}^{T-t} \gamma^l \delta_{t+l}.
$$

**Generalized Advantage Estimation (GAE)** introduces a shrinkage parameter
$\lambda \in [0, 1]$ that geometrically downweights distant residuals:

$$
A_t^{\lambda} = \sum_{l=0}^{T-t} (\gamma \lambda)^l \delta_{t+l}
= (1 - \lambda) \sum_{k=1}^{T-t} \lambda^{k-1} \big(G_t^{(k)} - v(s_t)\big)
  + \lambda^{T-t}\big(G_t - v(s_t)\big),
$$ (eq:gae-definition)

where $G_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l r_{t+l} + \gamma^k v(s_{t+k})$ is
the $k$-step bootstrapped return and the terminal weight $\lambda^{T-t}$ sits
on the full return $G_t - v(s_t)$ so that the weights sum to one (vanishing in
the infinite-horizon limit). When $v = v^{\pi}$, $\mathbb{E}[\delta_{t+l}
\mid s_t, a_t] = 0$ for $l \ge 1$, so $A_t^{\lambda}$ is unbiased for every
$\lambda \in [0, 1]$. With an approximate $v(\cdot; \boldsymbol{\theta})$,
$\lambda$ controls the bias-variance trade-off between two familiar extremes:

- **$\lambda = 1$:** $A_t^{1} = G_t - v(s_t)$ (Monte Carlo baseline; unbiased, high variance).
- **$\lambda = 0$:** $A_t^{0} = \delta_t = r_t + \gamma v(s_{t+1}) - v(s_t)$, giving **one-step Actor-Critic** with online updates $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \alpha_\theta \delta_t \nabla_{\boldsymbol{\theta}} v(s_t; \boldsymbol{\theta})$ and $\boldsymbol{w} \leftarrow \boldsymbol{w} + \alpha_w \delta_t \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}}(a_t \mid s_t)$.

Pairing $A_t^{\lambda}$ with the **$\lambda$-return** target
$G_t^{\lambda} = A_t^{\lambda} + v(s_t)$ for value regression gives batched
actor-critic with GAE.

```{prf:algorithm} Batched Actor-Critic with GAE
:label: policy-grad-gae-batch

**Input:** Policy $\pi_{\boldsymbol{w}}$, critic $v(\cdot; \boldsymbol{\theta})$, learning rates $\alpha_w, \alpha_\theta$, iterations $N$, batch size $B$, mini-batch size $M$, epochs $K, J$, parameters $\gamma, \lambda$

**Output:** Updated policy parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{w}, \boldsymbol{\theta}$
2. **for** iteration $= 1, \ldots, N$ **do**
    1. Collect $B$ trajectories with $\pi_{\boldsymbol{w}}$; compute $\delta_t = r_t + \gamma v(s_{t+1}; \boldsymbol{\theta}) - v(s_t; \boldsymbol{\theta})$ (with $v_{T+1} = 0$)
    2. Compute GAE backwards: $A_T = \delta_T$, and $A_t = \delta_t + (\gamma \lambda) A_{t+1}$ for $t = T - 1, \ldots, 0$
    3. Set targets $G_t^{\lambda} = A_t + v(s_t; \boldsymbol{\theta})$ and store $(s_t, a_t, A_t, G_t^{\lambda})$ in $\mathcal{D}$
    4. Fit critic for $K$ epochs of mini-batch GD on $L_v = \frac{1}{M}\sum (v(s; \boldsymbol{\theta}) - G^{\lambda})^2$
    5. Normalize advantages $A \leftarrow (A - \mu_A) / \sigma_A$
    6. Update policy for $J$ epochs of mini-batch GD on $L_\pi = -\frac{1}{M}\sum \log \pi_{\boldsymbol{w}}(a \mid s)\, A$
3. **return** $\boldsymbol{w}$
```

Algorithm {prf:ref}`policy-grad-gae-batch` computes $A_t^{\lambda}$ backwards
after an episode or rollout completes. For online updates at each step, swapping
the order of summation rewrites the same trajectory gradient in forward form:

$$
\sum_{t=0}^T \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}}(a_t \mid s_t) \sum_{l=0}^{T-t} (\gamma \lambda)^l \delta_{t+l}
= \sum_{k=0}^T \delta_k \underbrace{\sum_{t=0}^k (\gamma \lambda)^{k-t} \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}}(a_t \mid s_t)}_{\boldsymbol{e}_k},
$$

where the **eligibility trace** $\boldsymbol{e}_k = \gamma \lambda \boldsymbol{e}_{k-1} + \nabla_{\boldsymbol{w}} \log \pi_{\boldsymbol{w}}(a_k \mid s_k)$
(with $\boldsymbol{e}_{-1} = \mathbf{0}$) accumulates past score vectors online
and weights each incoming TD residual $\delta_k$ without waiting for future steps.

:::{iframe} ../interactive/policy-gradients-lab.html#view=gae
:label: fig-gae-weights
:width: 100%
:title: Generalized Advantage Estimation weighting and traces
:class: pg-gae-replay

Interactive view of GAE on a six-step episode. Adjusting $\lambda$ and $\gamma$
updates both the geometrically weighted TD residuals $(\gamma\lambda)^l \delta_l$
(left) and the finite-horizon convex weights on $k$-step returns, including the
terminal weight $\lambda^T$ on $G_0 - v(s_0)$ (right). The animation controls
compare the backward GAE recursion against forward eligibility-trace accumulation.
:::

## Likelihood Ratio Methods and PPO

Score-function updates discard trajectories after one gradient step (setting
$J > 1$ in {prf:ref}`policy-grad-gae-batch` without correcting for the policy
shift violates the on-policy assumption). Using the general likelihood-ratio
estimator ({eq}`eq:likelihood-ratio-general` in
[Gradient Estimation](gradient-estimation.md)) with proposal $\pi_q$, the
transition probabilities cancel in the trajectory ratio
$\rho(\tau) = \prod_{t=0}^T \rho_t$, where $\rho_t = \pi_{\boldsymbol{w}}(a_t \mid s_t) / \pi_q(a_t \mid s_t)$.

Because the cumulative product $\prod_{k=0}^t \rho_k$ has severe variance over
long horizons, TRPO and PPO drop the state-visitation mismatch and keep only
the per-step ratio $\rho_t$, approximating the policy gradient by

$$
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
\approx \mathbb{E}_{\tau \sim \pi_q}\left[\sum_{t=0}^T \rho_t \nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)\, A_t\right],
$$ (eq:lr-estimator)

which is the exact gradient of the **importance-weighted surrogate**

$$
L^{\text{IS}}(\boldsymbol{w}) = \mathbb{E}_{\tau \sim \pi_q}\left[\sum_{t=0}^T \rho_t A_t\right]
= (T + 1)\,\mathbb{E}_{(s, a) \sim \xi_{\pi_q}}\big[\rho(s, a)\, A(s, a)\big],
$$ (eq:importance-weighted-surrogate)

since $\nabla_{\boldsymbol{w}} \rho_t = \rho_t \nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)$,
and where

$$
\xi_{\pi_q}(s, a) = \frac{1}{T + 1}\sum_{t=0}^T d_t^{\pi_q}(s)\,\pi_q(a \mid s)
$$ (eq:time-marginal)

is the averaged time-marginal distribution over rollout steps.

The approximation {eq}`eq:lr-estimator` is accurate only when $\pi_{\boldsymbol{w}}$
stays close to $\pi_{\boldsymbol{w}_{\text{old}}} = \pi_q$; otherwise $\rho_t$
can explode (and importance sampling also requires the dominance condition
$\operatorname{supp}(\pi_{\boldsymbol{w}}) \subseteq \operatorname{supp}(\pi_q)$).
**Trust Region Policy Optimization (TRPO)** enforces closeness explicitly:

$$
\max_{\boldsymbol{w}} L^{\text{IS}}(\boldsymbol{w})
\quad \text{subject to} \quad
\mathbb{E}_s\big[D_{\text{KL}}(\pi_{\boldsymbol{w}_{\text{old}}}(\cdot \mid s) \,\|\, \pi_{\boldsymbol{w}}(\cdot \mid s))\big] \le \delta,
$$

solved via a second-order Fisher-matrix approximation and conjugate gradients.

**Proximal Policy Optimization (PPO)** avoids second-order constraints by
clipping the ratio directly in the per-sample objective:

$$
\ell^{\text{CLIP}}(\boldsymbol{w}; s, a, A)
= \min\!\Big(\rho(\boldsymbol{w}) A, \; \operatorname{clip}\big(\rho(\boldsymbol{w}), 1 - \epsilon, 1 + \epsilon\big) A\Big),
$$ (eq:ppo-per-sample)

with $\epsilon \in [0.1, 0.2]$. The population objective and its empirical
mini-batch plug-in estimator are

$$
L^{\text{CLIP}}(\boldsymbol{w}) = \mathbb{E}_{(s, a, A) \sim \xi_{\pi_{\boldsymbol{w}_{\text{old}}}}}\big[\ell^{\text{CLIP}}(\boldsymbol{w}; s, a, A)\big],
$$ (eq:ppo-clip-population)

$$
\hat{L}^{\text{CLIP}}(\boldsymbol{w}; \mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{(s, a, A) \in \mathcal{D}} \ell^{\text{CLIP}}(\boldsymbol{w}; s, a, A).
$$ (eq:ppo-clip)

The $\min$ operator creates a pessimistic lower bound: when $A > 0$, increasing
$\rho$ beyond $1 + \epsilon$ flattens the objective (zero gradient); when
$A < 0$, decreasing $\rho$ below $1 - \epsilon$ likewise flattens it. Moving in
the wrong direction remains unclipped so gradient ascent still corrects bad
updates.

:::{iframe} ../interactive/policy-gradients-lab.html#view=ppo
:label: fig-ppo-clipping-gate
:width: 100%
:title: PPO clipped surrogate objective
:class: pg-ppo-replay

Per-sample PPO objective $\ell^{\text{CLIP}}(\rho)$ as a function of the
probability ratio $\rho = \pi_{\boldsymbol{w}}(a \mid s)/\pi_{\text{old}}(a \mid s)$.
Flipping the sign of $A$ reverses which side is flattened to zero gradient while
leaving updates in the wrong direction unclipped.
:::

```{prf:algorithm} Proximal Policy Optimization (PPO-Clip)
:label: ppo

**Input:** Policy $\pi_{\boldsymbol{w}}$, critic $v(\cdot; \boldsymbol{\theta})$, clip $\epsilon$, learning rates $\alpha_w, \alpha_\theta$, iterations $N$, batch size $B$, mini-batch size $M$, epochs $K$, parameters $\gamma, \lambda$

**Output:** Updated parameters $\boldsymbol{w}$

1. Initialize $\boldsymbol{w}, \boldsymbol{\theta}$
2. **for** iteration $= 1, \ldots, N$ **do**
    1. Collect $B$ trajectories with $\pi_{\boldsymbol{w}}$; compute GAE advantages $A_t$, targets $G_t^{\lambda}$, and store $\log \pi_{\text{old}}(a_t \mid s_t)$
    2. Normalize advantages $A \leftarrow (A - \mu_A) / \sigma_A$
    3. **for** epoch $= 1, \ldots, K$ **do**
        1. **for** each mini-batch $\mathcal{B} \subset \mathcal{D}$ of size $M$ **do**
            1. Compute $\rho = \exp(\log \pi_{\boldsymbol{w}}(a \mid s) - \log \pi_{\text{old}}(a \mid s))$ and $\hat{L}^{\text{CLIP}}$ via {eq}`eq:ppo-clip`
            2. Update policy $\boldsymbol{w} \leftarrow \boldsymbol{w} + \alpha_w \nabla_{\boldsymbol{w}} \hat{L}^{\text{CLIP}}$ and critic $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \alpha_\theta \nabla_{\boldsymbol{\theta}} \frac{1}{|\mathcal{B}|}\sum (v(s; \boldsymbol{\theta}) - G^{\lambda})^2$
3. **return** $\boldsymbol{w}$
```

Clipping bounds local policy steps, but it neither guarantees finding a
successful controller nor enforces physical constraints absent from the reward.

## Experiment: PPO on the SwingRL Plant

The SwingRL model from the [modeling chapter](modeling-controlled-systems.md#internal-actuation-in-swingrl)
provides a matched comparison between supplied structure and sampled policy
optimization. Both controllers act on the same articulated standing rider, use
the same two bounded commands, receive the same observations, and count one
full unwrapped rotation as success. The structured controller receives a
phase-locked pumping rule whose phases were selected by a model sweep. PPO
receives trajectories and the environment reward.

The experiment asks whether the clipped policy-gradient update discovers a
full rotation under one fixed, reproducible protocol. The protocol was chosen
before inspecting the five final runs.

| quantity | value |
|---|---:|
| policy and value networks | separate $2 \times 64$ tanh networks |
| requested interactions | 1,000,000 per seed |
| rollout batch | 8 environments $\times$ 256 steps |
| PPO epochs and minibatch | 4 epochs, 256 samples |
| optimizer | Adam, learning rate $3\times10^{-4}$ with linear decay |
| discount and GAE | $\gamma=0.995$, $\lambda=0.95$ |
| clipping and entropy coefficients | $0.2$ and $0.001$ |
| seeds | 0, 1, 2, 3, 4 |
| evaluation | 100 fixed initial states every 50,000 requested interactions |

Each complete rollout batch contains 2,048 transitions, so the last update is
recorded at 1,001,472 interactions. A checkpoint is the first complete update
at or beyond its nominal 50,000-interaction target. Evaluation angles are
uniform between $-5^\circ$ and $5^\circ$, angular velocities are uniform
between $-0.1$ and $0.1$ rad/s, and the deterministic policy uses the tanh of
the Gaussian mean. The environment and the structured baseline use the same
100 states.

```{code-cell} python
:tags: [remove-input]
:label: fig-swing-ppo-replay
:caption: Recorded training replay for seed 0. Checkpoints occur every 50,000 requested interactions, with complete rollout batches producing the recorded counts shown by the slider. Each checkpoint uses the saved deterministic policy from the same $3^\circ$ initial angle. The curve shows raw completed-episode returns and an eight-point trailing mean. The 21 saved policies are compressed into 63 seconds; the overlay reports the original elapsed training time.

import sys
from pathlib import Path
from IPython.display import HTML, display

sys.path.insert(0, "code")
from swing_ppo import replay_player_html

display(HTML(replay_player_html(Path("_static/swing_ppo"))))
```

The replay is an illustration from one prespecified run, not the evidential
comparison. Future observations remain hidden until the movie reaches their
checkpoint. The five-seed result below carries the comparison across runs.

{download}`Download the recorded seed-0 replay <_static/swing_ppo/training_replay.mp4>`

```{figure} _static/swing_ppo/swing_ppo_learning.png
:label: fig-swing-ppo-learning
:alt: Two plots compare five PPO seeds with a structured SwingRL controller. PPO remains at zero success while its mean return improves slightly. The structured controller succeeds from every evaluation state and has a much larger return.
:width: 100%

Five prespecified PPO seeds evaluated on the same 100 fixed initial states. Thin blue traces show individual seeds; the solid trace and band show the mean and a two-sided 95% $t$ interval with seed as the statistical unit. PPO improves its return early but never completes a rotation. The structured controller succeeds from every state and obtains mean return 191.8; this value is annotated off scale in the return panel so that the smaller PPO change remains visible.
```

The final policies settle on low-motion behavior. Across the five showcase
rollouts, the largest angle lies between $5.45^\circ$ and $5.62^\circ$. Return
improves because the policy changes the rider while keeping effort and time
penalties modest, but the behavior never approaches the $360^\circ$ success
condition.

| controller | training transitions | held-out success | mean return | worst suspension tension |
|---|---:|---:|---:|---:|
| structured phase controller | 0 | 100% | 191.79 | $-637$ N |
| PPO, mean over five final policies | 1,001,472 per seed | 0% | $-5.11$ | $+387$ N |

The comparison does not establish a general ranking between control and RL.
The structured controller receives the oscillation phase and a controller
family adapted to the mechanism, while PPO must infer useful coordination from
sampled returns. Conversely, the structured controller's nominal success
requires negative suspension tension during 7.37 percent of its active steps.
A rigid rod can supply that outward force; a playground chain cannot. PPO
avoids the violation by barely moving, which is feasible but does not solve the
task.

The two failures answer different audit questions. Optimization has not found
a successful sampled policy under this protocol. The successful structured
policy exposes an inadequate rigid-link model. More interactions or a revised
learning objective might address the first failure. A unilateral chain model
or an explicit tension constraint is required for the second.

:::{admonition} Model audit
:class: tip
Suppose the success bonus were increased until PPO learned to rotate the rigid
link. Which reported metric would still prevent the result from establishing a
successful playground-swing controller? Identify the missing physical mode and
describe an evaluation that would expose it.
:::

The [complete Python implementation](code/swing_ppo.py) includes policy
sampling, tanh-corrected log probabilities, GAE, PPO updates, batched SwingRL
evaluation, checkpoint serialization, and replay rendering. The
[experiment record](artifacts/swing_ppo/README.md) specifies the artifact
layout and reproduction command. Policy training is deliberately absent from
the MyST build; the page reads the recorded checkpoints, tables, figures, and
movie.

## The Policy Gradient Theorem

We now connect these trajectory estimators to the discounted infinite-horizon
Bellman equation {cite}`sutton1999policy`. Using the Implicit Function Theorem
(the same tool used to differentiate fixed points in
[Entropy-Regularized DP](regularized-dp.md)), write discounted policy
optimization as a bilevel problem:

$$
\max_{\boldsymbol{w}} \; \alpha^\top \mathbf{v}_\gamma^{\pi_{\boldsymbol{w}}}
\qquad \text{subject to} \qquad
F(\mathbf{v}, \boldsymbol{w}) \equiv (\mathbf{I} - \gamma \mathbf{P}_{\pi_{\boldsymbol{w}}})\mathbf{v} - \mathbf{r}_{\pi_{\boldsymbol{w}}} = \mathbf{0}.
$$

Because $\partial F / \partial \mathbf{v} = \mathbf{I} - \gamma \mathbf{P}_{\pi_{\boldsymbol{w}}}$
is invertible for $\gamma < 1$, implicit differentiation
$d\mathbf{v}/d\boldsymbol{w} = -(\partial F / \partial \mathbf{v})^{-1} (\partial F / \partial \boldsymbol{w})$
gives

$$
\frac{\partial \mathbf{v}_\gamma^{\pi_{\boldsymbol{w}}}}{\partial \boldsymbol{w}}
= (\mathbf{I} - \gamma \mathbf{P}_{\pi_{\boldsymbol{w}}})^{-1}\left(\frac{\partial \mathbf{r}_{\pi_{\boldsymbol{w}}}}{\partial \boldsymbol{w}} + \gamma \frac{\partial \mathbf{P}_{\pi_{\boldsymbol{w}}}}{\partial \boldsymbol{w}}\mathbf{v}_\gamma^{\pi_{\boldsymbol{w}}}\right).
$$

Multiplying on the left by $\alpha^\top$ and defining the **discounted state
visitation measure** $\mathbf{x}_\alpha^\top \equiv \alpha^\top(\mathbf{I} - \gamma \mathbf{P}_{\pi_{\boldsymbol{w}}})^{-1}$
yields

$$
\begin{align*}
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
&= \mathbf{x}_\alpha^\top\left(\frac{\partial \mathbf{r}_{\pi_{\boldsymbol{w}}}}{\partial \boldsymbol{w}} + \gamma \frac{\partial \mathbf{P}_{\pi_{\boldsymbol{w}}}}{\partial \boldsymbol{w}}\mathbf{v}_\gamma^{\pi_{\boldsymbol{w}}}\right) \\
&= \sum_s x_\alpha(s)\sum_a \nabla_{\boldsymbol{w}}\pi_{\boldsymbol{w}}(a \mid s)\underbrace{\left(r(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, v_\gamma^{\pi_{\boldsymbol{w}}}(s')\right)}_{q^{\pi_{\boldsymbol{w}}}(s, a)}.
\end{align*}
$$

This is the **Policy Gradient Theorem**.

Since $\mathbf{x}_\alpha^\top \mathbf{1} = \alpha^\top(\mathbf{I} - \gamma \mathbf{P}_{\pi_{\boldsymbol{w}}})^{-1}\mathbf{1} = 1/(1 - \gamma)$,
defining the probability distribution $\boldsymbol{\xi}_\alpha = (1 - \gamma)\mathbf{x}_\alpha$
writes the gradient as an expectation:

$$
\nabla_{\boldsymbol{w}} J(\boldsymbol{w})
= \frac{1}{1 - \gamma}\,\mathbb{E}_{s \sim \boldsymbol{\xi}_\alpha}\left[\sum_a \nabla_{\boldsymbol{w}}\pi_{\boldsymbol{w}}(a \mid s)\, q^{\pi_{\boldsymbol{w}}}(s, a)\right].
$$

Expanding the Neumann series $\boldsymbol{\xi}_\alpha^\top = (1 - \gamma)\alpha^\top\sum_{k=0}^\infty (\gamma \mathbf{P}_{\pi_{\boldsymbol{w}}})^k$
and factoring out the $k = 0$ term gives the balance equation

$$
\boldsymbol{\xi}_\alpha^\top = (1 - \gamma)\alpha^\top + \gamma \boldsymbol{\xi}_\alpha^\top \mathbf{P}_{\pi_{\boldsymbol{w}}},
$$

showing that sampling from $\boldsymbol{\xi}_\alpha$ resets to $\alpha$ with
probability $1 - \gamma$ and otherwise follows $\mathbf{P}_{\pi_{\boldsymbol{w}}}$
with probability $\gamma$.

```{code-cell} python
import numpy as np

def sample_from_discounted_visitation(
    alpha, 
    policy, 
    transition_model, 
    gamma, 
    n_samples=1000
):
    """Sample states from the discounted visitation distribution."""
    samples = []
    n_states = len(alpha)
    rng = np.random.default_rng(2026)
    current_state = rng.choice(n_states, p=alpha)

    for _ in range(n_samples):
        samples.append(current_state)
        if rng.random() > gamma:
            current_state = rng.choice(n_states, p=alpha)
        else:
            action = rng.choice(len(policy(current_state)), p=policy(current_state))
            current_state = rng.choice(n_states, p=transition_model(current_state, action))
    return np.array(samples)

alpha = np.array([0.7, 0.3])
policy = lambda s: np.array([0.8, 0.2])
transition_model = lambda s, a: np.array([0.9, 0.1])
samples = sample_from_discounted_visitation(alpha, policy, transition_model, gamma=0.9)
print("Empirical state distribution:", np.bincount(samples) / len(samples))
```

In practice, resetting with probability $1 - \gamma$ truncates trajectories
before late rewards are reached, so implementations collect undiscounted
rollouts while retaining $\gamma$ inside advantage estimates (a biased but
empirically stronger estimator).

The bilevel structure behind the theorem also explains the stability condition
for **actor-critic** methods: the outer loop updates $\boldsymbol{w}$ using
the critic's estimates while the inner loop solves the Bellman equation for
$v^{\pi_{\boldsymbol{w}}}$. {cite:t}`konda2002thesis` established convergence
under a **two-timescale** condition in which the critic updates faster than
the actor ($\alpha_\theta > \alpha_w$, or multiple critic steps per actor step),
mirroring NFQCA's inner budgets ($K_q$ vs. $K_\pi$) and TD3's delayed policy
updates in [Amortized Action Optimization](amortized-action-optimization.md).

## Stochastic Value Gradients

When a differentiable dynamics model $s' = f(s, a, \xi)$ is available alongside
a reparameterized policy $a = \pi_{\boldsymbol{w}}(s, \epsilon)$, the pathwise
estimator ({eq}`eq:reparam-estimator`) differentiates through $n$ model rollout
steps before bootstrapping with a critic {cite}`Heess2015`:

$$
J^{\text{SVG}(n)}(\boldsymbol{w})
= \mathbb{E}_{\{\epsilon_i\}, \{\xi_i\}}\left[\sum_{i=0}^{n-1} \gamma^i r(s_i, a_i) + \gamma^n q(s_n, a_n; \boldsymbol{\theta})\right].
$$

Varying $n$ spans the entire continuum from model-free actor-critics to
model-based trajectory optimization:

| **Horizon $n$** | **Gradient path** | **Examples** | **Main error / cost** |
|:----------------|:------------------|:-------------|:----------------------|
| **SVG(0)** | Critic only ($\nabla_a q \cdot \nabla_{\boldsymbol{w}}\pi_{\boldsymbol{w}}$) | DDPG, TD3, SAC | Critic approximation error; model-free |
| **SVG($n$)** | $n$ model steps + terminal critic | Short-horizon model-based RL | Balances model drift vs. critic error |
| **SVG($\infty$)** | Full simulated trajectory (no critic) | PILCO {cite}`deisenroth2011pilco`, Dreamer {cite}`hafner2019dreamer` | Compounding model error; vanishing/exploding gradients |

On off-policy replay data, evaluating pathwise gradients requires the noise
$\epsilon$ that generated an observed action; for an invertible Gaussian policy
$a = \mu_{\boldsymbol{w}}(s) + \sigma_{\boldsymbol{w}}(s)\odot \epsilon$, this
can be inferred via $\epsilon = (a - \mu_{\boldsymbol{w}}(s))/\sigma_{\boldsymbol{w}}(s)$,
while environment noise $\xi$ is handled by deterministic models, re-simulation,
or importance weighting.

## Summary

Trajectory score functions give model-free policy gradients because transition
dynamics cancel in $\nabla_{\boldsymbol{w}} \log p(\tau; \boldsymbol{w})$.
Causality, state-dependent baselines, GAE, and PPO's clipped importance ratios
control variance and allow multi-epoch data reuse. The SwingRL experiment
separates algorithm diagnostics, task success, and physical model validity.
Implicit differentiation of the Bellman equation yields the Policy Gradient
Theorem and its two-timescale actor-critic structure, while Stochastic Value
Gradients connect reparameterized actor-critics ($\text{SVG}(0)$) back to
differentiable trajectory optimization ($\text{SVG}(\infty)$).

## Exercises

:::{exercise} Score-function requirement
:label: ex-pg-check-1

Does the likelihood-ratio policy-gradient estimator require differentiating the environment dynamics? Why?
:::

:::{solution} ex-pg-check-1
:class: dropdown

No. Because $\log p(\tau; \boldsymbol{w})$ separates into policy terms plus dynamics terms independent of $\boldsymbol{w}$, only $\nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)$ survives.
:::

:::{exercise} Baseline bias
:label: ex-pg-check-2

Why can a state-dependent baseline reduce variance without biasing the score-function policy gradient?
:::

:::{solution} ex-pg-check-2
:class: dropdown

By {eq}`eq:score-function-zero-mean`, $\mathbb{E}_{a_t}[\nabla_{\boldsymbol{w}}\log\pi_{\boldsymbol{w}}(a_t \mid s_t)] = 0$, so multiplying by any state-only function $b(s_t)$ adds zero expectation.
:::

:::{exercise} Computing GAE by hand
:label: ex-pg-gae-hand

A two-step episode with $\gamma = 0.9$ produces rewards $r_0 = 1$, $r_1 = 2$,
and value predictions $v(s_0) = 2.0$, $v(s_1) = 1.5$, $v(s_2) = 0$. Compute
$\delta_0, \delta_1$ and $A_0^{\lambda}$ for $\lambda \in \{0, 0.5, 1\}$, and
verify that $A_0^{1} = G_0 - v(s_0)$.
:::

:::{solution} ex-pg-gae-hand
:class: dropdown

$\delta_0 = 1 + 0.9(1.5) - 2.0 = 0.35$ and $\delta_1 = 2 + 0 - 1.5 = 0.50$.
Using $A_0^\lambda = \delta_0 + (\gamma \lambda)\delta_1$: $A_0^0 = 0.35$,
$A_0^{0.5} = 0.35 + 0.45(0.50) = 0.575$, and $A_0^1 = 0.35 + 0.9(0.50) = 0.80$.
Check: $G_0 - v(s_0) = (1 + 0.9 \times 2) - 2.0 = 0.80$.
:::

:::{exercise} PPO clipping and gradient cutoff
:label: ex-pg-ppo-clip

For $\ell^{\text{CLIP}}(\rho) = \min(\rho A, \operatorname{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A)$
with $\epsilon = 0.2$, evaluate $\ell^{\text{CLIP}}$ and $\partial \ell^{\text{CLIP}}/\partial \rho$
at $\rho = 1.3$ and $\rho = 0.7$ for both $A = +2$ and $A = -2$. When does
clipping zero out the gradient?
:::

:::{solution} ex-pg-ppo-clip
:class: dropdown

For $A = +2$: at $\rho = 1.3$, $\min(2.6, 2.4) = 2.4$ (gradient $0$); at
$\rho = 0.7$, $\min(1.4, 1.6) = 1.4$ (gradient $+2$). For $A = -2$: at
$\rho = 1.3$, $\min(-2.6, -2.4) = -2.6$ (gradient $-2$); at $\rho = 0.7$,
$\min(-1.4, -1.6) = -1.6$ (gradient $0$). Clipping zeroes the gradient only
once $\rho$ crosses the boundary in the improving direction, while keeping
corrections active if $\rho$ moves the wrong way.
:::

:::{exercise} Discounted visitation as a geometric process
:label: ex-pg-visitation

Using $\boldsymbol{\xi}_\alpha^\top = (1 - \gamma)\alpha^\top + \gamma \boldsymbol{\xi}_\alpha^\top \mathbf{P}_{\pi}$,
verify that $\boldsymbol{\xi}_\alpha^\top \mathbf{1} = 1$, and explain why
implementations typically collect undiscounted rollouts instead.
:::

:::{solution} ex-pg-visitation
:class: dropdown

Right-multiplying by $\mathbf{1}$ with $\mathbf{P}_\pi\mathbf{1} = \mathbf{1}$
and $\alpha^\top\mathbf{1} = 1$ gives $(1 - \gamma)\boldsymbol{\xi}_\alpha^\top\mathbf{1} = 1 - \gamma$,
so $\boldsymbol{\xi}_\alpha^\top\mathbf{1} = 1$. Sampling literally from
$\boldsymbol{\xi}_\alpha$ terminates episodes with probability $1 - \gamma$ at
every step, cutting off late rewards; running full episodes while discounting
advantages keeps the learning signal intact.
:::
