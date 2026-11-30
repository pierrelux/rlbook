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

# Gradient Estimation for Stochastic Objectives

The [previous chapter](amortized-action-optimization.md) differentiated a
deterministic actor through a learned critic. Stochastic policies and
stochastic objectives place a sampled variable between the parameters and the
outcome: optimizing expected return, or matching a stochastic policy to a
Boltzmann target, requires differentiating an expectation whose sampling
distribution depends on the parameters.

Two constructions solve this problem. A **change of measure** produces the
likelihood-ratio (or score-function) estimator, which differentiates the log
density of the sample and treats the integrand as a black box. A **change of
variables** produces the reparameterization (or pathwise) estimator, which
expresses the sample as a differentiable transformation of parameter-free
noise. The next two chapters apply both: reparameterization drives soft
actor-critic and stochastic value gradients, while likelihood ratios drive
REINFORCE and PPO.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Explain why differentiating a sample average directly is biased when the sampling distribution depends on the parameters
- Derive the likelihood-ratio (score-function) and reparameterization (pathwise) gradient estimators
- State the differentiability and support assumptions required by each estimator, including why discrete actions favor score functions or relaxations
- Compare the bias and variance of naive, score-function, and reparameterization estimators on a concrete problem

**Prerequisites:** expectations, probability densities, the change-of-variables rule, and Monte Carlo sample averages ([Fitted Value Methods](monte-carlo-bellman-estimation.md)).
::::

## Derivative Estimation for Stochastic Optimization

Consider minimizing or maximizing an objective written as an expectation over a
parameter-dependent distribution:

$$
J(\theta) = \mathbb{E}_{x \sim p(x; \theta)}[f(x, \theta)] = \int f(x, \theta) p(x; \theta) \, dx.
$$

For concreteness, take $x \sim \mathcal{N}(\theta, 1)$ and
$f(x, \theta) = x^2 \theta$. In general the integral has no closed form, so one
might approximate $J(\theta)$ by a sample average,

$$
J(\theta) \approx \frac{1}{N}\sum_{i=1}^N f(x_i, \theta), \qquad x_i \sim p(x; \theta),
$$

and differentiate that average with respect to $\theta$:

$$
\hat{g}_{\text{naive}}(\theta) = \frac{1}{N}\sum_{i=1}^N \frac{\partial f(x_i, \theta)}{\partial \theta}.
$$

This naive estimator is biased because it treats the samples $x_i$ as fixed
constants and ignores how the distribution $p(x; \theta)$ shifts with $\theta$.
Under regularity conditions allowing differentiation under the integral sign,
the product rule gives the true derivative:

$$
\frac{d}{d\theta}J(\theta)
= \int \frac{\partial}{\partial \theta}\big[f(x, \theta) p(x; \theta)\big]\, dx
= \int \frac{\partial f(x, \theta)}{\partial \theta} p(x; \theta)\, dx
  + \int f(x, \theta) \frac{\partial p(x; \theta)}{\partial \theta}\, dx.
$$ (eq:stoch-grad-product)

The first integral is already an expectation under $p(x; \theta)$ and is what
$\hat{g}_{\text{naive}}$ estimates. The second integral is not written as an
expectation under any probability distribution because $\partial p / \partial
\theta$ need not be nonnegative or integrate to one. Two transformations turn
{eq}`eq:stoch-grad-product` into an expectation that can be estimated without
bias by Monte Carlo: a change of measure, or a change of variables.

### The Likelihood Ratio Method

To remove the $\theta$-dependence from the sampling measure, rewrite $J(\theta)$
as an expectation under a fixed proposal distribution $q(x)$ whose support
covers the support of $p(x; \theta)$:

$$
J(\theta) = \int f(x, \theta) \frac{p(x; \theta)}{q(x)} q(x)\, dx
= \mathbb{E}_{x \sim q}\big[f(x, \theta)\,\rho(x; q, \theta)\big],
$$

where $\rho(x; q, \theta) \equiv p(x; \theta) / q(x)$ is the **likelihood
ratio** (or importance weight). Because $q$ does not depend on $\theta$, the
derivative passes directly inside the expectation:

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{x \sim q}\left[
  f(x, \theta) \frac{\partial \rho}{\partial \theta}(x; q, \theta)
  + \rho(x; q, \theta) \frac{\partial f}{\partial \theta}(x, \theta)
\right].
$$ (eq:likelihood-ratio-general)

Using the log-derivative identity $\partial_\theta p(x; \theta) = p(x; \theta)
\partial_\theta \log p(x; \theta)$, the partial derivative of $\rho$ is

$$
\frac{\partial \rho}{\partial \theta}(x; q, \theta)
= \frac{1}{q(x)}\frac{\partial p(x; \theta)}{\partial \theta}
= \rho(x; q, \theta)\,\frac{\partial \log p(x; \theta)}{\partial \theta}.
$$

Equation {eq}`eq:likelihood-ratio-general` is valid for any fixed proposal $q$
and is the basis for off-policy policy gradients and PPO in
[Policy Gradients and Actor-Critic](policy-gradients.md). For the on-policy
case, fix an arbitrary reference point $\theta_0$ and choose the fixed proposal
$q(x) = p(x; \theta_0)$. Evaluating at $\theta = \theta_0$ sets
$\rho(x; q, \theta_0) = 1$, and because $\theta_0$ was arbitrary we drop the
subscript to obtain the **score-function estimator**:

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{x \sim p(x; \theta)}\left[
  f(x, \theta)\,\frac{\partial \log p(x; \theta)}{\partial \theta}
  + \frac{\partial f(x, \theta)}{\partial \theta}
\right].
$$ (eq:score-function-estimator)

The quantity $\partial_\theta \log p(x; \theta)$ is the **score function**.
When $f(x)$ does not depend explicitly on $\theta$, the second term vanishes
and {eq}`eq:score-function-estimator` never differentiates $f$: it applies to
discrete random variables, nondifferentiable objectives, and black-box
simulators as long as $\log p(x; \theta)$ is differentiable. That generality
comes at the cost of high variance because the estimator relies only on scalar
evaluations of $f(x)$ rather than its slope $\nabla_x f(x)$.

### The Reparameterization Trick

The second approach eliminates $\theta$ from the sampling distribution by a
change of variables. Express $x$ as a deterministic transformation of
parameter-free base noise $\epsilon \sim q(\epsilon)$:

$$
x = g(\epsilon, \theta), \qquad \epsilon \sim q(\epsilon).
$$

For a univariate Gaussian $x \sim \mathcal{N}(\mu, \sigma^2)$, this is the
location-scale map $x = \mu + \sigma \epsilon$ with $\epsilon \sim
\mathcal{N}(0, 1)$; for a multivariate Gaussian $\mathcal{N}(\boldsymbol{\mu},
\boldsymbol{\Sigma})$, it is $\boldsymbol{x} = \boldsymbol{\mu} +
\boldsymbol{\Sigma}^{1/2}\boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon}
\sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\boldsymbol{\Sigma}^{1/2}$
computed by Cholesky factorization. Substituting $x = g(\epsilon, \theta)$
moves $\theta$ out of the measure and into the integrand:

$$
J(\theta) = \mathbb{E}_{\epsilon \sim q(\epsilon)}\Big[f\big(g(\epsilon, \theta), \theta\big)\Big].
$$

When $f$ and $g$ are differentiable, differentiating under the expectation
yields the **reparameterization (pathwise) gradient estimator**:

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{\epsilon \sim q(\epsilon)}\left[
  \nabla_x f\big(g(\epsilon, \theta), \theta\big)\,\frac{\partial g(\epsilon, \theta)}{\partial \theta}
  + \frac{\partial f}{\partial \theta}\big(g(\epsilon, \theta), \theta\big)
\right].
$$ (eq:reparam-estimator)

Unlike {eq}`eq:score-function-estimator`, this estimator propagates the local
derivative $\nabla_x f$ backward through the sampling map $g(\epsilon, \theta)$,
which typically yields much lower variance. It requires both a differentiable
integrand $f$ and a differentiable map $g$, so it does not apply directly to
black-box objectives or discrete random variables.

#### Discrete Variables and the Gumbel-Softmax Relaxation

A categorical random variable with probabilities $\{\pi_1, \ldots, \pi_K\}$ can
be written as a deterministic transformation of independent $\text{Gumbel}(0,
1)$ noise via the **Gumbel-Max trick**,

$$
x = \arg\max_{j \in \{1,\ldots,K\}} (\log \pi_j + g_j), \qquad g_j = -\log(-\log u_j), \quad u_j \sim \text{Uniform}(0, 1).
$$

To verify that $P(x = i) = \pi_i$, recall that a standard Gumbel variable has
CDF $F(t) = \exp(-e^{-t})$ and density $f(t) = \exp(-t - e^{-t})$. Conditioned
on $g_i = t$, the event $\{x = i\}$ is the intersection of the independent
events $\{g_j < t + \log(\pi_i / \pi_j)\}$ for all $j \neq i$, whose product of
probabilities is

$$
P(x = i \mid g_i = t)
= \prod_{j \neq i} \exp\!\left(-e^{-t}\frac{\pi_j}{\pi_i}\right)
= \exp\!\left(-e^{-t}\frac{1 - \pi_i}{\pi_i}\right).
$$

Multiplying by $f(t)$ and substituting $u = e^{-t} / \pi_i$ (so $e^{-t} dt =
-\pi_i \, du$) integrates out $g_i$:

$$
P(x = i)
= \int_{-\infty}^{\infty} \exp\!\left(-t - \frac{e^{-t}}{\pi_i}\right) dt
= \pi_i \int_0^{\infty} e^{-u}\, du
= \pi_i.
$$

Because $\arg\max$ has zero gradient almost everywhere, this exact
reparameterization is not differentiable. Replacing $\arg\max$ by a
temperature-scaled softmax produces the **Gumbel-Softmax (Concrete)**
relaxation on the probability simplex:

$$
z_i = \frac{\exp((\log \pi_i + g_i)/\tau)}{\sum_{j=1}^K \exp((\log \pi_j + g_j)/\tau)}.
$$

As $\tau \to 0$, $\boldsymbol{z}$ approaches a one-hot categorical sample with
increasingly noisy gradients; larger $\tau$ produces smoother gradients at the
cost of bias relative to the discrete distribution.

```{prf:remark} Bounded continuous reparameterizations
:class: dropdown

When samples must lie in a bounded interval, inverse-CDF transforms provide
differentiable maps from $u \sim \text{Uniform}(0, 1)$. For a standard normal
truncated to $[a, b]$, $x = \Phi^{-1}(u\Phi(b) + (1-u)\Phi(a))$, where $\Phi$
is the standard normal CDF. On the unit interval $[0, 1]$, where the Beta
distribution lacks a closed-form inverse CDF, the Kumaraswamy distribution with
density $f(x; \alpha, \beta) = \alpha\beta x^{\alpha - 1}(1 - x^\alpha)^{\beta - 1}$
and CDF $F(x) = 1 - (1 - x^\alpha)^\beta$ inverts directly to
$x = \big(1 - (1 - u)^{1/\beta}\big)^{1/\alpha}$.
```

### Comparing the Two Estimators

| **Property** | **Likelihood ratio (score function)** | **Reparameterization (pathwise)** |
|:-------------|:--------------------------------------|:----------------------------------|
| Mechanism | Change of measure ($\rho = p_\theta / q$) | Change of variables ($x = g(\epsilon, \theta)$) |
| Requires $\nabla_x f$? | No (works for black-box $f$) | Yes |
| Discrete $x$? | Directly supported | Only via continuous relaxation (biased) |
| Typical variance | High (often needs baselines) | Low |
| Where used next | REINFORCE, Actor-Critic, PPO | SAC, Stochastic Value Gradients (SVG) |

### Numerical Analysis of Gradient Estimators

Return to the concrete objective

$$
J(\theta) = \mathbb{E}_{x \sim \mathcal{N}(\theta, 1)}[x^2 \theta].
$$

Because $\mathbb{E}[x^2] = \text{Var}(x) + (\mathbb{E}[x])^2 = 1 + \theta^2$,
the exact objective is $J(\theta) = \theta(1 + \theta^2)$ and its derivative is
$J'(\theta) = 1 + 3\theta^2$. At $\theta = 1$, the true gradient is $4$.

We compare the three estimators over 1,000 independent trials, each using a
batch of $N = 1{,}000$ samples:

1. **Naive estimator:** $\hat{g}_{\text{naive}}(\theta) = \frac{1}{N}\sum_{i=1}^N x_i^2$. Since $\mathbb{E}[x^2] = 1 + \theta^2 = 2$, this carries a systematic bias of $-2$.
2. **Score-function estimator:** Since $\partial_\theta \log \mathcal{N}(x \mid \theta, 1) = x - \theta$,
   $$\hat{g}_{\text{SF}}(\theta) = \frac{1}{N}\sum_{i=1}^N \big[x_i^2\theta(x_i - \theta) + x_i^2\big],$$
   which is unbiased with $\mathbb{E}[\hat{g}_{\text{SF}}] = 4$.
3. **Reparameterization estimator:** Writing $x_i = \theta + \epsilon_i$ with $\epsilon_i \sim \mathcal{N}(0, 1)$ gives $f(\theta + \epsilon_i, \theta) = (\theta + \epsilon_i)^2 \theta$, whose derivative is
   $$\hat{g}_{\text{RT}}(\theta) = \frac{1}{N}\sum_{i=1}^N \big[2\theta(\theta + \epsilon_i) + (\theta + \epsilon_i)^2\big],$$
   also unbiased with $\mathbb{E}[\hat{g}_{\text{RT}}] = 4$.

```{code-cell} python
:tags: [hide-input]

%config InlineBackend.figure_format = 'retina'
import jax
import jax.numpy as jnp
import altair as alt
import numpy as np
import pandas as pd

key = jax.random.PRNGKey(0)

# Define the objective function f(x,θ) = x²θ where x ~ N(θ, 1)
def objective(x, theta):
    return x**2 * theta

# Naive Monte Carlo gradient estimation
@jax.jit
def naive_gradient_batch(key, theta):
    samples = jax.random.normal(key, (1000,)) + theta
    # Use jax.grad on the objective with respect to theta
    grad_fn = jax.grad(lambda t: jnp.mean(objective(samples, t)))
    return grad_fn(theta)

# Score function estimator (REINFORCE)
@jax.jit
def score_function_batch(key, theta):
    samples = jax.random.normal(key, (1000,)) + theta
    # f(x,θ) * ∂logp(x|θ)/∂θ + ∂f(x,θ)/∂θ
    # score function for N(θ,1) is (x-θ)
    score = samples - theta
    return jnp.mean(objective(samples, theta) * score + samples**2)

# Reparameterization gradient
@jax.jit
def reparam_gradient_batch(key, theta):
    eps = jax.random.normal(key, (1000,))
    # Use reparameterization x = θ + ε, ε ~ N(0,1)
    grad_fn = jax.grad(lambda t: jnp.mean(objective(t + eps, t)))
    return grad_fn(theta)

# Run trials
n_trials = 1000
theta = 1.0
true_grad = 1 + 3 * theta**2

keys = jax.random.split(key, n_trials)
naive_estimates = jnp.array([naive_gradient_batch(k, theta) for k in keys])
score_estimates = jnp.array([score_function_batch(k, theta) for k in keys])
reparam_estimates = jnp.array([reparam_gradient_batch(k, theta) for k in keys])

# Print statistics
methods = {
    'Naive': naive_estimates,
    'Score Function': score_estimates, 
    'Reparameterization': reparam_estimates
}

for name, estimates in methods.items():
    bias = jnp.mean(estimates) - true_grad
    variance = jnp.var(estimates)
    print(f"\n{name}:")
    print(f"Mean: {jnp.mean(estimates):.6f}")
    print(f"Bias: {bias:.6f}")
    print(f"Variance: {variance:.6f}")
    print(f"MSE: {bias**2 + variance:.6f}")

gradient_data = pd.concat(
    [
        pd.DataFrame({
            "Estimator": name,
            "Gradient estimate": np.asarray(estimates),
        })
        for name, estimates in methods.items()
    ],
    ignore_index=True,
)
estimator_pick = alt.selection_point(fields=["Estimator"], bind="legend")

density = (
    alt.Chart(gradient_data)
    .transform_density(
        "Gradient estimate",
        as_=["Gradient estimate", "Density"],
        groupby=["Estimator"],
    )
    .mark_area(opacity=0.45, line=True)
    .encode(
        x=alt.X("Gradient estimate:Q", title="Gradient estimate"),
        y=alt.Y("Density:Q", stack=None),
        color=alt.Color("Estimator:N", legend=alt.Legend(orient="top")),
        opacity=alt.condition(estimator_pick, alt.value(0.55), alt.value(0.08)),
        tooltip=["Estimator:N"],
    )
    .add_params(estimator_pick)
)

truth = (
    alt.Chart(pd.DataFrame({"True gradient": [true_grad]}))
    .mark_rule(color="#b91c1c", strokeDash=[6, 4], size=2)
    .encode(x="True gradient:Q")
)

(density + truth).properties(
    height=340,
    title=f"Gradient estimator distributions (θ={theta}, true gradient={true_grad:.2f})",
)

```

The experiment confirms the trade-off. The naive estimator has low variance
but misses the true gradient by $-2.0$. Both the score-function and
reparameterization estimators are centered on $4.0$, and reparameterization
achieves substantially lower variance by using the derivative of $f$ with
respect to $x$.

## Summary and Outlook

Differentiating an expectation whose measure depends on $\theta$ requires
accounting for the shift in the sampling distribution. The likelihood-ratio
method changes the measure to a fixed proposal and differentiates $\log p(x;
\theta)$, working even for discrete variables and black-box objectives at the
cost of higher variance. Reparameterization changes variables to parameter-free
noise and differentiates through $f(g(\epsilon, \theta), \theta)$, lowering
variance whenever a differentiable path exists.

The next two chapters put both estimators to work in reinforcement learning.
[Regularized and residual-based policy learning](regularized-policy-learning.md)
uses reparameterization to train a stochastic continuous-action actor in soft
actor-critic, while [Policy gradients and actor-critic](policy-gradients.md)
applies likelihood ratios directly to trajectories to derive REINFORCE,
actor-critic methods, and PPO.

## Exercises

:::{exercise} Reparameterization boundary
:label: ex-pg-check-3

Give one setting where the score-function method applies but a pathwise
reparameterization gradient is not directly available.
:::

:::{solution} ex-pg-check-3
:class: dropdown

A policy with discrete actions is the standard example: discrete samples are
not differentiable functions of continuous noise, while their log probabilities
$\log \pi_{\boldsymbol{w}}(a \mid s)$ remain differentiable in the policy
parameters. The same holds when the objective $f(x)$ is a black-box simulator
whose gradient $\nabla_x f$ is unavailable.
:::

:::{exercise} Both estimators on a quadratic expectation
:label: ex-grad-est-quadratic

Let $J(\mu) = \mathbb{E}_{x \sim \mathcal{N}(\mu, \sigma^2)}[x^2]$ with fixed
$\sigma > 0$.

1. Compute the exact derivative $J'(\mu)$.
2. Write down the single-sample score-function estimator $\hat{g}_{\text{SF}}$ and the single-sample reparameterization estimator $\hat{g}_{\text{RT}}$.
3. Compare $\text{Var}(\hat{g}_{\text{RT}})$ and $\text{Var}(\hat{g}_{\text{SF}})$ at $\mu = 0$ and $\sigma = 1$.
:::

:::{solution} ex-grad-est-quadratic
:class: dropdown

1. $J(\mu) = \mu^2 + \sigma^2$, so $J'(\mu) = 2\mu$.
2. Score function: $\partial_\mu \log p(x; \mu) = (x - \mu)/\sigma^2$, so $\hat{g}_{\text{SF}} = x^2 (x - \mu)/\sigma^2$. Reparameterization: $x = \mu + \sigma \epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$, so $\hat{g}_{\text{RT}} = 2(\mu + \sigma\epsilon)$.
3. At $\mu = 0, \sigma = 1$, both have mean $0$. For $\hat{g}_{\text{RT}} = 2\epsilon$, $\text{Var}(\hat{g}_{\text{RT}}) = 4$. For $\hat{g}_{\text{SF}} = x^3$ with $x \sim \mathcal{N}(0, 1)$, $\text{Var}(x^3) = \mathbb{E}[x^6] = 15$, nearly four times larger.
:::

:::{exercise} Zero-mean score identity
:label: ex-grad-est-zero-score

Show that $\mathbb{E}_{x \sim p(x; \theta)}[\nabla_\theta \log p(x; \theta)] = 0$
under standard regularity conditions, and explain why subtracting any
constant $c$ from $f(x)$ in {eq}`eq:score-function-estimator` leaves the
score-function estimator unbiased while changing its variance.
:::

:::{solution} ex-grad-est-zero-score
:class: dropdown

Because $\int p(x; \theta)\,dx = 1$, differentiating both sides gives
$0 = \nabla_\theta \int p(x; \theta)\,dx = \int \nabla_\theta p(x; \theta)\,dx = \int p(x; \theta)\nabla_\theta \log p(x; \theta)\,dx = \mathbb{E}[\nabla_\theta \log p(x; \theta)]$.
Therefore $\mathbb{E}[c\,\nabla_\theta \log p(x; \theta)] = c \cdot 0 = 0$, so
replacing $f(x)$ with $f(x) - c$ leaves the expectation unchanged while
typically shrinking the variance when $c \approx \mathbb{E}[f(x)]$ (the
control-variate principle used for policy-gradient baselines).
:::
