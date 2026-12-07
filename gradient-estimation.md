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
deterministic actor through a critic. Stochastic policies and expected-return
objectives introduce a sampled variable whose distribution depends on the
parameters $\theta$. Two constructions estimate the gradient of such an
expectation without bias: a **change of measure** (the likelihood-ratio or
score-function estimator) and a **change of variables** (the reparameterization
or pathwise estimator). The next two chapters apply both: reparameterization
powers soft actor-critic and stochastic value gradients, while likelihood
ratios power REINFORCE and PPO.

::::{admonition} Learning Goals
:class: note

After completing this chapter, you should be able to:
- Explain why differentiating a Monte Carlo average directly is biased when the sampling distribution depends on $\theta$
- Derive the likelihood-ratio (score-function) and reparameterization gradient estimators
- Identify the differentiability, support, and variance trade-offs that govern when to use each estimator

**Prerequisites:** probability densities, the change-of-variables rule, and Monte Carlo estimation ([Fitted Value Methods](monte-carlo-bellman-estimation.md)).
::::

## The Derivative of an Expectation

Consider optimizing an expected objective

$$
J(\theta) = \mathbb{E}_{x \sim p(x; \theta)}[f(x, \theta)] = \int f(x, \theta) p(x; \theta) \, dx.
$$

Differentiating the sample average $\frac{1}{N}\sum_{i=1}^N f(x_i, \theta)$
directly gives $\hat{g}_{\text{naive}}(\theta) = \frac{1}{N}\sum_{i=1}^N
\partial_\theta f(x_i, \theta)$, which is biased because it ignores the
dependence of the samples on $\theta$. By the product rule,

$$
\frac{d}{d\theta}J(\theta)
= \int \frac{\partial f(x, \theta)}{\partial \theta} p(x; \theta)\, dx
  + \int f(x, \theta) \frac{\partial p(x; \theta)}{\partial \theta}\, dx.
$$ (eq:stoch-grad-product)

The first integral is an expectation under $p(x; \theta)$; the second is not,
because $\partial_\theta p$ is not a density. Passing the derivative inside the
integral in {eq}`eq:stoch-grad-product` requires standard integrability
conditions and a support of $p(x; \theta)$ that does not depend on $\theta$. If
the support moves with $\theta$, as in $x \sim \operatorname{Uniform}(0, \theta)$
with $\theta > 0$, Leibniz's rule adds a boundary term $f(\theta, \theta)/\theta$
that {eq}`eq:stoch-grad-product` omits. When the support is fixed, we convert
the second term into an expectation by either a change of measure or a change of
variables.

## The Likelihood Ratio Method

Introduce a fixed proposal distribution $q(x)$ covering the support of
$p(x; \theta)$, with **likelihood ratio** $\rho(x; q, \theta) \equiv
p(x; \theta) / q(x)$. Rewriting $J(\theta) = \mathbb{E}_{x \sim q}[f(x, \theta)
\rho(x; q, \theta)]$ removes $\theta$ from the sampling measure, so
differentiating inside the expectation gives

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{x \sim q}\left[
  f(x, \theta)\,\rho(x; q, \theta)\,\frac{\partial \log p(x; \theta)}{\partial \theta}
  + \rho(x; q, \theta)\,\frac{\partial f(x, \theta)}{\partial \theta}
\right],
$$ (eq:likelihood-ratio-general)

using $\partial_\theta \rho = \frac{1}{q}\partial_\theta p = \rho\,\partial_\theta \log p$.
Keeping $q \neq p(\cdot;\theta)$ enables off-policy reuse (the basis of PPO in
[Policy Gradients and Actor-Critic](policy-gradients.md)). Setting the fixed
proposal to $q(x) = p(x; \theta_0)$ and evaluating at $\theta = \theta_0$ sets
$\rho = 1$; dropping the arbitrary subscript gives the **score-function
estimator**:

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{x \sim p(x; \theta)}\left[
  f(x, \theta)\,\frac{\partial \log p(x; \theta)}{\partial \theta}
  + \frac{\partial f(x, \theta)}{\partial \theta}
\right].
$$ (eq:score-function-estimator)

When $f(x)$ does not depend explicitly on $\theta$, {eq}`eq:score-function-estimator`
never differentiates $f$: it works for discrete variables and black-box
simulators whenever $\log p(x; \theta)$ is differentiable, at the cost of
higher variance. For a Gaussian perturbation $p(x; \theta) = \mathcal{N}(\theta, \sigma^2 I)$,
writing $x = \theta + \sigma \epsilon$ turns {eq}`eq:score-function-estimator`
into $\mathbb{E}_{\epsilon}[f(\theta + \sigma\epsilon)\,\epsilon / \sigma]$,
which is a smoothed finite-difference estimator related to the sampling-based
updates in [Model Predictive Path Integral Control](model-predictive-path-integral-control.md).

Because $\int p(x; \theta)\,dx = 1$ for all $\theta$, differentiating under the
integral gives the **zero-mean score identity**
$\mathbb{E}_{x \sim p(x; \theta)}[\nabla_\theta \log p(x; \theta)] = 0$.
Subtracting any constant baseline $b$ from $f(x)$ therefore preserves
unbiasedness while changing the variance. Conversely, shifting $f(x)$ to
$f(x) + c$ adds $c^2 \operatorname{Var}(\nabla_\theta \log p(x; \theta))$ to the
variance of the score-function estimator, which is why score-function methods
rely heavily on baselines in [Policy Gradients and Actor-Critic](policy-gradients.md).

The likelihood ratio method grew out of discrete-event simulation and
stochastic optimization. Rubinstein developed it as the score function method
{cite}`rubinstein1993discrete`, Glynn analyzed it for stochastic systems
{cite}`glynn1990likelihood`, and L'Écuyer showed that the likelihood ratio,
score function and infinitesimal perturbation analysis (pathwise) estimators
are special cases of one derivation {cite}`lecuyer1990unified`. Williams
introduced the same estimator to reinforcement learning as REINFORCE
{cite}`williams1992reinforce`; {cite}`mohamed2020monte` survey its use in
machine learning. In [Policy Gradients and Actor-Critic](policy-gradients.md),
$x$ becomes a whole trajectory, and because the dynamics do not depend on the
policy parameters, they drop out of $\nabla \log p$.

## The Reparameterization Trick

Express $x$ as a deterministic map of parameter-free base noise
$\epsilon \sim q(\epsilon)$:

$$
x = g(\epsilon, \theta), \qquad \epsilon \sim q(\epsilon).
$$

For a Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, this is
$\boldsymbol{x} = \boldsymbol{\mu} + \boldsymbol{\Sigma}^{1/2}\boldsymbol{\epsilon}$
with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ (and
$x = \mu + \sigma\epsilon$ in 1D). The same construction applies to any
**location-scale family**, whose members are the laws of $\mu + \sigma\epsilon$
for one fixed base law of $\epsilon$: the Gaussian, Laplace, logistic, Cauchy
and Student-$t$ (fixed degrees of freedom) families all qualify. Membership in
the exponential family is neither necessary nor sufficient: the Laplace and
Cauchy families are location-scale but not exponential families, and the gamma
family with unknown shape is an exponential family that is not location-scale.
For such laws, $g$ is an inverse CDF or another sampler, whose derivative in
$\theta$ may require implicit differentiation. Substituting $x = g(\epsilon, \theta)$ moves
$\theta$ into the integrand, giving the **reparameterization (pathwise)
estimator**:

$$
\frac{d}{d\theta}J(\theta)
= \mathbb{E}_{\epsilon \sim q(\epsilon)}\left[
  \nabla_x f\big(g(\epsilon, \theta), \theta\big)\,\frac{\partial g(\epsilon, \theta)}{\partial \theta}
  + \frac{\partial f}{\partial \theta}\big(g(\epsilon, \theta), \theta\big)
\right].
$$ (eq:reparam-estimator)

Because {eq}`eq:reparam-estimator` uses the local slope $\nabla_x f$, its
variance is typically much lower than {eq}`eq:score-function-estimator`, and it
is invariant to additive shifts $f(x) \mapsto f(x) + c$ since $\nabla_x(f + c) = \nabla_x f$.
Moving $\theta$ into $g(\epsilon, \theta)$ also handles parameter-dependent
supports without dropping boundary terms (for $x \sim \operatorname{Uniform}(0, \theta)$,
setting $x = \theta u$ with $u \sim \operatorname{Uniform}(0, 1)$ gives the
exact derivative). However, {eq}`eq:reparam-estimator` requires both $f$ and $g$
to be differentiable. Discrete variables require a continuous relaxation such as
Gumbel-Softmax, discontinuous objectives such as step indicators $\mathbf{1}_{x > 0}$
yield zero pathwise gradients almost everywhere (making the estimator biased),
and highly oscillatory or chaotic objectives can produce large slopes $\nabla_x f$
whose variance exceeds that of the score-function estimator.

```{prf:remark} Gumbel-Softmax, bounded, and squashed reparameterizations
:class: dropdown

**Discrete relaxation (Gumbel-Softmax).** A categorical draw with probabilities
$\{\pi_1, \ldots, \pi_K\}$ equals $\arg\max_j (\log \pi_j + g_j)$ for i.i.d.
$g_j = -\log(-\log u_j) \sim \text{Gumbel}(0, 1)$, $u_j \sim \text{Uniform}(0,1)$.
Indeed, conditioned on $g_i = t$, the events $\{g_j < t + \log(\pi_i/\pi_j)\}$
are independent with product $\prod_{j\neq i}\exp(-e^{-t}\pi_j/\pi_i) = \exp(-e^{-t}(1-\pi_i)/\pi_i)$;
multiplying by the Gumbel density $\exp(-t - e^{-t})$ and substituting
$u = e^{-t}/\pi_i$ integrates to $\pi_i \int_0^\infty e^{-u}\,du = \pi_i$.
Replacing $\arg\max$ by a temperature-$\tau$ softmax yields differentiable
simplex samples $z_i = \exp((\log\pi_i + g_i)/\tau) / \sum_j \exp((\log\pi_j + g_j)/\tau)$,
trading low bias ($\tau \to 0$) against smooth gradients (larger $\tau$).

**Bounded variables.** Inverse-CDF maps from $u \sim \text{Uniform}(0, 1)$
handle bounded intervals: $x = \Phi^{-1}(u\Phi(b) + (1-u)\Phi(a))$ for a
truncated standard normal on $[a, b]$, and $x = (1 - (1 - u)^{1/\beta})^{1/\alpha}$
for the Kumaraswamy distribution on $[0, 1]$.

**Squashed Gaussians (`tanh`-normal).** Continuous-action policies with box
bounds $a \in (-1, 1)^m$ often sample an unconstrained Gaussian
$u = \mu_\theta + \sigma_\theta \odot \epsilon$ and apply $a = \tanh(u)$. By
the change-of-variables formula, the log-density acquires a Jacobian correction:
$\log \pi_\theta(a) = \log p_\theta(u) - \sum_{i=1}^m \log\big(1 - \tanh^2(u_i)\big)$,
which is used in SAC ([Regularized Policy Learning](regularized-policy-learning.md))
and bounded-action PPO ([Policy Gradients and Actor-Critic](policy-gradients.md)).
```

| **Property** | **Likelihood ratio (score function)** | **Reparameterization (pathwise)** |
|:-------------|:--------------------------------------|:----------------------------------|
| Mechanism | Change of measure ($\rho = p_\theta / q$) | Change of variables ($x = g(\epsilon, \theta)$) |
| Needs $\nabla_x f$? | No (works for black-box or step $f$) | Yes (biased on discontinuous $f$) |
| Discrete $x$? | Direct | Only via continuous relaxation (biased) |
| $\theta$-dependent support? | Biased (misses boundary term) | Handled via $g(\epsilon, \theta)$ |
| Typical variance | High (grows with shifts $f + c$; paired with baselines) | Low on smooth $f$ (can explode on chaotic or oscillatory $f$) |
| Used next in | REINFORCE, Actor-Critic, PPO | SAC, Stochastic Value Gradients |

The interactive figure below compares the two mechanisms directly on
$J(\theta) = \mathbb{E}_{x \sim \mathcal{N}(\theta, \sigma^2)}[f(x) + c]$.
Toggle the additive shift $c$ and baseline $b$ to see how score-function
variance grows with shifts while reparameterization stays unchanged, then switch
to the step or oscillatory objective to see where pathwise gradients fail.

:::{iframe} ../interactive/gradient-estimation.html
:label: fig-gradient-estimation-compare
:width: 100%
:title: Score function versus reparameterization
:class: gradient-estimation-replay

Interactive comparison of likelihood-ratio (change of measure) and
reparameterization (change of variables) gradient estimators. As $\theta$ moves,
the left panel keeps samples fixed and updates their signed score weights,
whereas the right panel slides samples $x_i = \theta + \sigma\epsilon_i$ along
$f(x)$ and reads their local slopes $f'(x_i)$. The bottom strip summarizes 200
Monte Carlo trials against the exact derivative $J'(\theta)$.
:::

## Numerical Comparison

Take $J(\theta) = \mathbb{E}_{x \sim \mathcal{N}(\theta, 1)}[x^2 \theta] =
\theta(1 + \theta^2)$, whose exact derivative is $J'(\theta) = 1 + 3\theta^2$
(equal to $4$ at $\theta = 1$). Across 1,000 trials of $N = 1{,}000$ samples:

- **Naive:** $\frac{1}{N}\sum_i x_i^2$, biased by $-2$ since $\mathbb{E}[x^2] = 2$.
- **Score function:** $\frac{1}{N}\sum_i [x_i^2\theta(x_i - \theta) + x_i^2]$ (unbiased, higher variance).
- **Reparameterization ($x_i = \theta + \epsilon_i$):** $\frac{1}{N}\sum_i [2\theta(\theta + \epsilon_i) + (\theta + \epsilon_i)^2]$ (unbiased, lower variance).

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

The naive estimator sits tightly around $2.0$ (wrong by $-2.0$). Both unbiased
estimators center on $4.0$, with reparameterization achieving much lower
variance.

## Summary and Outlook

The likelihood-ratio estimator differentiates $\log p(x; \theta)$ and works on
discrete or black-box problems; reparameterization differentiates through
$f(g(\epsilon, \theta), \theta)$ for lower variance when a smooth path exists.
Next, [Regularized and Residual-Based Policy Learning](regularized-policy-learning.md)
uses reparameterization to train stochastic continuous-action policies in SAC,
and [Policy Gradients and Actor-Critic](policy-gradients.md) applies likelihood
ratios directly to trajectories for REINFORCE and PPO.

## Exercises

:::{exercise} Reparameterization boundary
:label: ex-pg-check-3

Give one setting where the score-function method applies but a pathwise
reparameterization gradient is not directly available.
:::

:::{solution} ex-pg-check-3
:class: dropdown

Discrete actions (samples are not differentiable in continuous noise, whereas
$\log \pi_{\boldsymbol{w}}(a \mid s)$ is differentiable) or a black-box
objective $f(x)$ whose gradient $\nabla_x f$ is unavailable.
:::

:::{exercise} Both estimators on a quadratic expectation
:label: ex-grad-est-quadratic

Let $J(\mu) = \mathbb{E}_{x \sim \mathcal{N}(\mu, \sigma^2)}[x^2]$ with fixed
$\sigma > 0$. Find $J'(\mu)$, write the single-sample score-function and
reparameterization estimators, and compare their variances at $\mu = 0, \sigma = 1$.
:::

:::{solution} ex-grad-est-quadratic
:class: dropdown

$J(\mu) = \mu^2 + \sigma^2 \implies J'(\mu) = 2\mu$. Score function:
$\hat{g}_{\text{SF}} = x^2(x - \mu)/\sigma^2$; reparameterization ($x = \mu +
\sigma\epsilon$): $\hat{g}_{\text{RT}} = 2(\mu + \sigma\epsilon)$. At
$\mu = 0, \sigma = 1$, $\operatorname{Var}(\hat{g}_{\text{RT}}) = 4$ versus
$\operatorname{Var}(\hat{g}_{\text{SF}}) = \mathbb{E}[x^6] = 15$.
:::

:::{exercise} Zero-mean score identity
:label: ex-grad-est-zero-score

Show that $\mathbb{E}_{x \sim p(x; \theta)}[\nabla_\theta \log p(x; \theta)] = 0$,
and explain why subtracting any constant $c$ from $f(x)$ in
{eq}`eq:score-function-estimator` preserves unbiasedness while changing variance.
:::

:::{solution} ex-grad-est-zero-score
:class: dropdown

Differentiating $\int p(x; \theta)\,dx = 1$ gives
$0 = \int \nabla_\theta p(x; \theta)\,dx = \int p(x; \theta)\nabla_\theta \log p(x; \theta)\,dx = \mathbb{E}[\nabla_\theta \log p(x; \theta)]$.
Hence $\mathbb{E}[c\,\nabla_\theta \log p(x; \theta)] = 0$, leaving the
expectation unchanged while reducing variance when $c \approx \mathbb{E}[f(x)]$.
:::
