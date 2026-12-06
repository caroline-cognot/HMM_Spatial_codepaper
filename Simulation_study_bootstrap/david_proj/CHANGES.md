# Changes from Caroline's code

This folder reimplements the real-data fit and the parametric bootstrap of the rain generator on
SmoothPeriodicStatsModels (SPSM) v4. The reference is Caroline's code:

- the bootstrap: `../simulation_study.jl`, with `../EGPD_functions.jl`, `../EGPD_class.jl` and `../covariance_functions.jl`;
- the real-data fit: `../../00data/data_selection.jl` (stations and distances),
  `../../13PeriodicHMMSpatialBernoulli/test_real_data.jl` (HMM),
  `../../23precip_intensity/01_marginal_estimation.jl` (margins) and `02_covariance_estimation.jl` (latent covariance).

| Here | Role | Caroline's counterpart |
|---|---|---|
| `ecad_data.jl` | reads the ECA&D files, computes the distances | `00data/data_selection.jl` and its CSV files |
| `rain_margins.jl` | mixed uniform + EGPD margins, their fit | `EGPD_functions.jl`, `EGPD_class.jl` |
| `gaussian_field.jl` | Gneiting–Matérn covariance, latent field, pairwise likelihood, fit | `covariance_functions.jl` |
| `fit_real_data.jl` | the whole real-data fit, `fit_rain_generator` | the three real-data scripts |
| `simulation_study.jl` | one bootstrap replicate per run | `simulation_study.jl` |
| `convert_paper_fit.jl` | the paper's fit in the SPSM v4 convention, `paper_fit.jld2` | — |

The bootstrap refits each replicate with `fit_rain_generator`, the same function as the real-data
fit, so both use the same procedure and settings.

The changes fall in four groups:
1. speed-ups that leave the results unchanged;
2. fixes of errors;
3. changes to the estimation, which change the estimates;
4. the simulation of the latent field, which is still open (section 6).

---

## 1. Speed-ups with unchanged results

**Pairwise likelihood of the latent field.** It is the same function as in Caroline's `fit_mple`.
On a random field with dry sites (37 stations, 150 days, three values of $\theta$), the two codes
agree to a relative $10^{-15}$, the order of the floating-point sum. What changed:

- **Only the pairs that count are visited.** Caroline's loop runs over all $N^2$ pairs of days and
  keeps those at most 10 days apart. Here the site pairs within `maxdist` are listed once, and
  only lags $u = 0, \dots, 10$ are visited.
- **Each unordered pair is visited once.** Caroline's code sums each pair in both orders, because
  the bivariate CDF approximation `norm_cdf_2d_vfast` is not symmetric. `pair_loglikelihood_both`
  returns that same two-term sum.
- **Dry–dry pairs are skipped.** They contribute exactly 0 in both codes.
- **Constants are computed once.**
  - The parts of `norm_cdf_2d_vfast` that depend only on $\rho$ are computed once per (pair, lag).
  - $\operatorname{erf}(c/\sqrt2)$ is computed once per (site, day).
  - Against the version without this, the loss at 8 values of $\theta$, the gradient at 3, and a
    full covariance fit are bit-for-bit identical; the fit takes the same 3272 loss calls. The
    gradient is about $1.1\times$ faster.

**Margins.** The objective is Caroline's `fit_EGPD_periodic` loglikelihood with the same
$\kappa$ penalty, written with SPSM's `PeriodicNLL` and a preallocated buffer. The fit with all
states pooled does not depend on the states, so it is run once per data set.

**Forward simulation of the latent field.** `simulate_latent_field` is Caroline's
`simulate_iterative(gf, times, lag, Y, Pdry)`, same law. The regressions on the $m = 0, \dots, 10$
previous days are computed once, with `/` instead of `inv`, so draws match up to rounding.

**Range M-step of the spatial HMM: found, not applied.** A rewrite of SPSM's range objective
computes each quantile and bivariate CDF once. It takes the M-step from 61 s to 4.9 s per EM
iteration, with the loss, the gradient and the fitted $\theta^R$ bit-for-bit identical. It
belongs in SPSM; this project pins SPSM 4.1.0, so it needs an SPSM release first.

**Already the case in Caroline's code:** results depend on the number of threads. The
likelihood sum is split by thread, and the E-step's random streams are split by thread chunk.

---

## 2. Fixes

### 2.1 Station coordinates and distances

`00data/data_selection.jl` converts `±DDD:MM:SS` to decimal degrees as
$$\big(|d| + m/60 + s/3600\big)\cdot\operatorname{sign}(d),$$
with $d$ the degrees, $m$ the minutes and $s$ the seconds. For a longitude below $1^\circ$ in
absolute value, $d = 0$ and $\operatorname{sign}(0) = 0$, so the longitude becomes $0$. Six of the
37 stations are hit:

| Station | Longitude (ECA&D) | Stored by `data_selection.jl` |
|---|---|---|
| Bordeaux-Mérignac | $-0.691^\circ$ | $0$ |
| Caen-Carpiquet | $-0.456^\circ$ | $0$ |
| Alençon | $+0.110^\circ$ | $0$ |
| Poitiers-Biard | $+0.314^\circ$ | $0$ |
| Tours | $+0.727^\circ$ | $0$ |
| Mont-de-Marsan | $-0.500^\circ$ | $0$ |

Tarbes-Ossun is listed at $+000{:}00{:}00$ in the ECA&D file, so it is unaffected. Over all pairs, paper distance / correct
distance ranges from 0.67 to 1.40; the largest error is 54.7 km. For example, Bourges–Tours is
183.2 km in the paper, 130.4 km in truth.

The error matters for the occurrences. The paper's spatial HMM scores a loglikelihood of
$-284\,960$ with its own distances, and $-284\,686$ with the correct ones, unchanged otherwise.

`ecad_data.jl` reads the ECA&D `stations.txt` directly. It takes the sign from the string, so
`-000:41:29` is negative, and computes great-circle (haversine) distances on a sphere of radius
6371 km. It selects the same 37 stations, in the same order.

### 2.2 Logistic convention

Before v4, SPSM and Caroline's margins wrote probabilities as $1/(1+e^{\eta})$. SPSM v4 uses
$\operatorname{logistic}(\eta) = 1/(1+e^{-\eta})$. `convert_paper_fit.jl` flips the signs of
$\theta^B$ (HMM emissions), $p$ (small-rain probability) and $\xi$ (EGPD shape) once, and writes
`paper_fit.jld2`. Fits made here use the v4 convention throughout.

### 2.3 Initial conditions of a replicate

In Caroline's bootstrap, the day before day 1 is chosen three different ways:
- the HMM simulation uses its own default;
- the dry probabilities use "all wet" (`fill(1, ...)`; the comment says "dry");
- the HMM fit draws it at random.

Here every replicate starts from the same, observed day, used for the simulation, the dry
probabilities and the fit:

- $Y_{\rm past}$ is the occurrences observed on 1972-12-31 (`observed_occurrences`). 36 of the 37
  stations have data that day. Limoges-Bellegarde, whose series starts on 1973-01-01, takes the
  value of its nearest station, Poitiers (105 km): dry. 7 stations are wet: Pointe de la Hague in
  the north (1/18), and in the south Nice, Montpellier, St-Girons, Perpignan, Bastia and Ajaccio
  (6/19).
- The hidden state of 1973-01-01 is state 4, the dry state (`Z_START`): the true model's initial
  distribution is the unit vector on it. The Viterbi path of the real data is also in state 4 on its
  first ten days.

### 2.4 The bootstrap refits as the real data were fitted

Caroline's bootstrap fitted with lighter settings than her real-data fit:

| Setting | Caroline, real data | Caroline, bootstrap | Here, both |
|---|---|---|---|
| EM iterations, independent HMM | 10 000 | 100 | 10 000 |
| `Yₜ_extanted` of the slice initialization | `[-12, -7, 0, 6, 13]` | default | `[-12, -7, 0, 6, 13]` |
| Spatial EM iterations | 100 | 20 | 50 |
| Nelder–Mead iterations, pooled margins | 5 000 | 50 | 5 000 |

Smaller differences:
- **Initial state distribution of the true model:** the fitted `hmm.a` in Caroline's code, the unit vector on state 4 here (section 2.3).
- **Real-data fit:** day 1 (1973-01-01) is the previous day of the fitted series, so 18 626 days
  are fitted, against 18 627 with a random previous day.

---

## 3. Changes to the estimation

### 3.1 HMM: several starts

**Model.** Hidden states $Z_n \in \{1, \dots, K\}$ with periodic transitions. Given $Z_n = k$ and
the previous day, site $s$ is wet with probability $\lambda_{k,t,s}(Y_{s,n-1})$. The sites are
coupled by a Gaussian copula of range $R_k(t)$:
$$Y_{s,n} = \mathbf 1\{W_{s,n} \le \Phi^{-1}(\lambda_{k,t,s})\}, \qquad W_n \sim \mathcal N\big(0, \Sigma_{R_k(t)}\big).$$
So $P(Y_n \mid Z_n)$ is a $D$-dimensional orthant probability, computed by quasi-Monte Carlo (QMC).

**The EM is not a true EM.** With $\gamma_n(k) = P(Z_n = k \mid Y)$ from the E-step:
- the transitions and $\lambda$ are updated from site-by-site expected counts;
- $R$ is updated by maximizing a pairwise composite likelihood, over pairs closer than
  `tdist` × the largest distance.

Neither step maximizes
$$Q(\theta \mid \theta^{(m)}) = \sum_n \sum_k \gamma_n(k) \log P_\theta(y_n \mid Z_n = k, y_{n-1}) + (\text{transitions}),$$
so the loglikelihood $\ell(\theta^{(m)})$ need not increase. `fit_mle` returns the best iterate,
so the result depends on the starting point.

**What the runs show:**
- **Real data, peaks early, then declines:**
  - started from the paper's fitted HMM, $\ell$ falls from $-284\,686$ to $-284\,930$ in 20 iterations;
  - started from an independent HMM, $\ell$ peaks at iteration 6 ($-284\,679$), then falls by about 250 by iteration 50.
- **Simulated data, plateaus:** $\ell$ levels off by iteration 10–15, then moves within $\pm 5$ (QMC noise).
  When the model is right, the composite steps and the likelihood share the truth as their solution;
  on real data they drift apart.
- **The independent HMM that starts the spatial EM has several optima:** $-317\,181$ (most seeds),
  $-317\,196$, $-319\,919$, $-319\,949$.
  - The first new fit had one start, a bad one: its spatial HMM reached $-285\,179$, against $-284\,683$ for the paper.

**Change:** `STARTS = 5` independent HMMs; the best one starts the spatial EM (`MAXITER_SPATIAL = 20`;
the real-data fit ran 50 iterations, and its best is the 6th).

### 3.2 Margins: binomial $p$

A wet-day amount $r$ in state $k$, at site $s$, on day $t$ of the year, is uniform on $[a, b] = [0.1, 1]$
mm with probability $p_{k,s}(t)$, and $b$ + EGPD$(\kappa, \sigma, \xi)$ otherwise. Each parameter is
a link of a degree-2 trigonometric polynomial,
$$x(t) = \big(1, \cos\omega t, \sin\omega t, \cos 2\omega t, \sin 2\omega t\big), \qquad \omega = 2\pi/T,$$
so there are $3 \times 5 = 15$ EGPD coefficients per (state, site).

**Small-rain probability.**
- Caroline fits by least squares of logit daily proportions,
  $$\hat\theta^p = \arg\min_\theta \sum_{t:\, 0 < \hat p_t < 1} \big(\operatorname{logit}\hat p_t - x(t)^\top\theta\big)^2.$$
  It drops days with proportion 0 or 1 and weighs every day the same, whatever its number of wet days $m_t$.
- Here: binomial maximum likelihood, by Newton's method, with $c_t$ the number of wet days with $r \le b$:
  $$\hat\theta^p = \arg\min_\theta \sum_t \Big[m_t \log\big(1 + e^{x_t^\top\theta}\big) - c_t\, x_t^\top\theta\Big].$$
  Each wet day is at most $b$ with probability $p(t)$, so this is the model's likelihood: a
  logistic regression of $\mathbf 1\{r \le b\}$ on $x(t)$, the same principle as the EGPD fit.

**Why.** A cell has few wet days on a given day of the year, over the 51 years: $m_t$ has median 4
and quartiles 1 and 8. So 31% of the (cell, day) proportions are 0 or 1, and least squares drops
them. Dropping them pulls the estimate toward $1/2$. With $p = 0.2$ and $m_t = 2$,
$\hat p_t \in \{0, \tfrac12, 1\}$; only $\tfrac12$ is kept, and least squares returns exactly 0.5.

In the dry state, where most wet days are drizzle, this is what happens. Mean of $p(t)$ over the
year and the stations:

| State | Share of wet days $\le 1$ mm | Binomial | Least squares | Paper |
|---|---|---|---|---|
| 1 | 0.253 | 0.271 | 0.272 | 0.271 |
| 2 | 0.483 | 0.512 | 0.496 | 0.502 |
| 3 | 0.438 | 0.461 | 0.466 | 0.468 |
| 4 | 0.703 | 0.713 | 0.565 | 0.566 |

The binomial and least-squares columns are fitted on the states of the current fit; the paper
column is the paper's margins.

With the real wet-day counts and $p$ known (the binomial curves, 100 draws per cell), least squares
is off by $-0.171$ on average in state 4, binomial by $0.000$. The mean absolute error of the curve
is 0.192 against 0.041 in state 4, and 0.018–0.056 against 0.013–0.027 in the other states.

**EGPD.** Caroline's objective, unchanged. For the excesses $y_i = r_i - b$ on days $t_i$, with
$w_t$ the share of excesses on day $t$:
$$\hat\theta = \arg\min_\theta\; -\sum_i \log f_\theta(y_i; t_i) + \frac{1}{0.1}\sum_t w_t\big(\kappa_\theta(t) - 1\big)^2,$$
by Nelder–Mead: the carrier's normalization `beta_inc` has no derivative in $\kappa$. L-BFGS on
the same objective reaches the same loss and the same curves.

**Shrinkage toward the pooled fit: an option, off by default.**
- Some (state, site) cells have 5–20 excesses for 15 coefficients, and $w_t = 0$ on days without
  data, so the polynomials can run away between observations.
- On the states of the first new fit (one bad HMM start):
  - 4 cells reached $\max_t \sigma(t) > 100$ mm, the largest $2.8\times10^{15}$;
  - 79 cells reached $\max_t \xi(t) > 0.5$;
  - one simulation produced a day of $2.9\times10^{15}$ mm.
- Adding $\lambda\|\theta - \theta_{\rm pooled}\|^2$ to each state's loss, with $\theta_{\rm pooled}$
  the fit with the states pooled at the same site ($\lambda = 1$, plus 10 on the seasonal
  coefficients of $\xi$), removed this. It changes the paper's method, so it is off by default
  (`SHRINKAGE = SHRINKAGE_ξ = 0`) and left for StochasticWeatherGenerators. Each state's fit
  starts from the pooled fit, as in Caroline's code.
- On the states of the current fit, without shrinkage, $\sigma$ stays below 31 mm but $\xi$ does not:
  - 75 of the 148 cells reach $\max_t \xi(t) > 0.5$, and 36 reach 0.9 or more;
  - in 55 cells the $1 - 10^{-4}$ quantile of a wet-day amount exceeds 1000 mm, the largest
    $5.6\times10^4$ mm.

  The paper's margins behave the same way: 76 cells above 0.5, 39 at 0.9 or more, 58 above
  1000 mm. With shrinkage: 11 cells above 0.5, largest quantile 2.7 m.

**Limit that remains.** The tail is too heavy even with the states pooled:

| Amounts above | 50 mm | 100 mm | 150 mm | 200 mm |
|---|---|---|---|---|
| Expected, pooled fit | 969 | 119 | 36 | 17 |
| Observed | 860 | 86 | 21 | 6 |

That is a limitation of the EGPD model, not of the fit.

### 3.3 Covariance: the optimizer

Caroline calls `solve(prob, LBFGS(); maxiters=100)` with bounds. With bounds this is Optim's
`Fminbox` (log-barrier) around L-BFGS with the Hager–Zhang line search. The objective has cliffs,
where that line search shrinks its step to machine precision. In one fit:
- 1981 of 3271 loss calls moved $\theta$ by less than $10^{-6}$ relative;
- the fit took about 3.2 h.

Here: `LBFGS(linesearch = BackTracking())` and `reltol = 1e-12`. A backtracking step accepts $s$
as soon as
$$f(\theta + s\,d) \le f(\theta) + c\, s\, \nabla f(\theta)^\top d,$$
using values only. The fit takes about 10 min and ends with an objective 3.7 lower (better).

---

## 4. Results

### 4.1 Real data: the new fit against the paper's

`results/real_data_fit.jld2` is the fit of `fit_real_data.jl` with the changes of sections 2 and 3,
without shrinkage (seed 0). `paper_fit.jld2` is the paper's fit. Both are scored on the same data
with the same code.

**HMM.** Same data, corrected distances, two quasi-Monte-Carlo seeds:

| | New fit | Paper |
|---|---|---|
| Loglikelihood, seed 1 | $-284\,674.8$ | $-284\,685.9$ |
| Loglikelihood, seed 2 | $-284\,683.8$ | $-284\,693.8$ |

- The new HMM is 10–11 higher. With its own, wrong distances, the paper's HMM scores $-284\,960$.
- The Viterbi paths agree on 96.3% of days, with the same state labels.
- State frequencies, ranges, $P(\text{wet})$ and transitions agree within about 0.01; the largest
  gap in $P(\text{wet})$ is 0.049.

**Margins**, means over sites and days:

| State | $p$, new | $p$, paper | $\xi$, new | $\xi$, paper |
|---|---|---|---|---|
| 1 | 0.271 | 0.271 | 0.099 | 0.102 |
| 2 | 0.512 | 0.502 | 0.211 | 0.200 |
| 3 | 0.461 | 0.468 | 0.187 | 0.200 |
| 4 | 0.713 | 0.566 | 0.201 | 0.227 |

- $p$ differs in state 4 only: binomial against least squares (section 3.2). $\kappa$ and $\sigma$
  agree within 6%.
- The tails are as heavy: 75 against 76 cells with $\max_t \xi(t) > 0.5$, and 55 against 58 cells
  whose $1 - 10^{-4}$ quantile exceeds 1000 mm.
- Loglikelihood of the wet-day amounts, each fit on its own states: $-702\,706$ against
  $-704\,636$ over the finite terms. The paper's margins also put an infinite density on 4
  observed amounts.

**Covariance.** The parameters differ, the correlation function hardly does:

| | $c$ | $a$ | $\alpha$ | $\beta$ | $\delta$ | $\nu$ |
|---|---|---|---|---|---|---|
| New | 301.1 | 0.698 | 0.933 | 0.872 | 0.751 | 0.463 |
| Paper | 305.2 | 0.610 | 0.999 | 0.756 | 0.593 | 0.448 |

| $C(h, u)$, new / paper | $h = 0$ | 50 km | 100 km | 300 km |
|---|---|---|---|---|
| $u = 0$ | 1 / 1 | 0.826 / 0.818 | 0.691 / 0.683 | 0.347 / 0.342 |
| $u = 1$ day | 0.172 / 0.172 | 0.152 / 0.151 | 0.136 / 0.135 | 0.088 / 0.088 |
| $u = 2$ days | 0.033 / 0.036 | 0.031 / 0.033 | 0.028 / 0.031 | 0.021 / 0.023 |

As in section 6.5, $a, \beta, \delta$ are weakly identified one by one while $C_\theta(h, u)$ is
well identified. Each $\theta$ wins on its own latent field, by 197 and by 100 in pairwise loglikelihood.

**Simulations of 1973–2023**, three per fit (seeds 1–3), started as in `simulation_study.jl`, with
the Gibbs latent field (3 sweeps, section 6.3); the paper's fit with its own distances:

| | Wet share | Mean wet amount | Days > 100 mm | > 200 mm | > 1000 mm | Largest day |
|---|---|---|---|---|---|---|
| Observed | 0.443 | 4.74 mm | 86 | 6 | 0 | 300 mm |
| New | 0.441–0.444 | 4.69–4.75 mm | 127–146 | 26–35 | 1–5 | 1152–5187 mm |
| Paper | 0.440–0.444 | 4.71–4.76 mm, $\infty$ once | 141–145 | 21–34 | 2–5 | 3386–3650 mm, $\infty$ once |

- Occurrences and mean amounts match the data. Both fits give 3.5–6 times the observed days above
  200 mm: that is the EGPD tail (section 3.2), not the changes.
- The paper's fit drew an infinite amount once, from its cell with an infinite quantile.
- The earlier fit, with margins shrunk toward the pooled fit, gave 98–125 days above 100 mm, 10–15
  above 200 mm, and largest days of 631–928 mm. The first new fit (one HMM start, section 3.1)
  drew a day of $2.9\times10^{15}$ mm.

### 4.2 One bootstrap replicate

Seed 1, forward latent field, about 51 min, drawn from the earlier fit with shrunk margins:
- **HMM.** On the simulated data, the refit scores 408 above the true model.
  - That is the in-sample gain expected for its 936 parameters, about $936/2 = 468$.
  - $\hat z$ agrees with $z$ on 85.7% of days, up to relabelling.
- **Margins given the true $z$**, mean absolute error of the curves:

  | | $p$ | $\kappa$ | $\sigma$ | $\xi$ |
  |---|---|---|---|---|
  | Error | 0.026 | 0.17 | 0.66 mm | 0.052 |
  | True mean | 0.49 | 0.92 | 5.1 mm | 0.147 |

- **Covariance.** Biased in time, even given the true $z$: $\beta \to 0$ and $\delta \to 10$, its
  upper bound. Section 6.

---

## 5. Settings

In `fit_real_data.jl`:

| Constant | Value | Meaning |
|---|---|---|
| `STARTS` | 5 | independent HMMs; the best starts the spatial EM |
| `MAXITER_SPATIAL` | 20 | spatial EM iterations; the peak comes by 6 (real data) or 15 (simulated) |
| `SHRINKAGE`, `SHRINKAGE_ξ` | 0, 0 | weights toward the pooled margins; 1 and 10 tame the tails (section 3.2) |
| `LAG` | 10 | days a simulated day is conditioned on |

---

## 6. The simulation of the latent field

### 6.1 The model

- **Latent field.** $X_n \in \mathbb R^D$ is the field on day $n$: centred, stationary, Gaussian, unit
  variance, with $\operatorname{Cov}(X_n, X_{n+u}) = C_\theta(u)$ the Gneiting–Matérn correlation
  $$C_\theta(h, u) = \psi(u)^{-(\delta + \beta)}\, \mathcal M_\nu\!\Big(\frac{h}{c\, \psi(u)^{\beta/2}}\Big), \qquad \psi(u) = 1 + (u/a)^{2\alpha},$$
  where $\mathcal M_\nu$ is the Matérn correlation of smoothness $\nu$.
- **Occurrences.** $Y$ comes from the HMM. Site $s$ is wet on day $n$ when $X_{s,n} \ge c_{s,n}$,
  with $c_{s,n} = \Phi^{-1}(p^{\rm dry}_{s,n})$. So $Y_n$ fixes the region where $X_n$ lies,
  $$A_n = \big\{x \in \mathbb R^D :\ x_s \ge c_{s,n} \text{ where wet},\ x_s < c_{s,n} \text{ where dry}\big\}.$$
- **Amounts.** The amount at a wet site is the quantile of its margin at level
  $\big(\Phi(X_{s,n}) - p^{\rm dry}_{s,n}\big) / \big(1 - p^{\rm dry}_{s,n}\big)$.

**From the amounts to the field.** Write $Y = \mathbf 1\{R \ge 0.1\}$ for the occurrences and $R^+$
for the amounts of the wet site-days. The amounts fix the occurrences, so their likelihood splits in two:
$$\ell(R_{1:N}) = P(Y_{1:N})\; \ell(R^+_{1:N} \mid Y_{1:N}).$$
- **$P(Y_{1:N})$ is the HMM,** fitted first. The states then fix $p^{\rm dry}$ and the margins, and
  everything below is given them: the Viterbi path $\hat z$ in a fit, the simulated $z$ in a simulation.
- **$\ell(R^+ \mid Y)$ is the rain field.** At a wet site the amount is an increasing function of the field,
  $x_{s,n} = \Phi^{-1}\big(p^{\rm dry}_{s,n} + (1 - p^{\rm dry}_{s,n})\, F_{s,n}(R_{s,n})\big)$ with $F_{s,n}$
  the margin's cdf. Write $x = (x^w, x^d)$ for the field's wet and dry values. Then
  $$\ell(R^+ \mid Y) = J(R^+) \int \pi_\theta(x^w, x^d \mid Y)\, dx^d,$$
  where $J$ is the Jacobian of the change of variables, which depends on the margins only, and
  $\pi_\theta$ is the model's law of the field, the Gaussian field given the occurrences:
  $$\pi_\theta(x_{1:N} \mid Y) \;\propto\; \varphi(x_{1:N};\, 0, \Sigma_\theta)\, \prod_n \mathbf 1\{x_n \in A_n\}.$$
- **Simulating $R^+$ given $Y$** is drawing $X$ from $\pi_\theta(\cdot \mid Y)$, dry values included,
  and transforming its wet values.

With $L$ days of memory, the Gaussian factors into one-day conditionals,
$\varphi(x_{1:N}) \approx \prod_n \varphi_D(x_n;\, \mu_n, S)$, where
$$\mu_n = W\,[x_{n-1}; \dots; x_{n-L}], \qquad S = C_\theta(0) - W\, C_{\rm cross}^\top.$$
So
$$\pi_\theta(x_{1:N} \mid Y) \;\propto\; \prod_n \varphi_D(x_n;\, \mu_n, S)\; \mathbf 1\{x_n \in A_n\}.$$
This is the law the pairwise likelihood assumes, on the real data and in the bootstrap.

### 6.2 What the forward simulator draws

**The chain rule.** Day by day, the rain-field likelihood factors exactly:
$$\ell(R^+_{1:N} \mid Y_{1:N}) = \ell(R^+_1 \mid Y_{1:N}) \prod_{n=2}^{N} \ell(R^+_n \mid R^+_{1:n-1}, Y_{1:N}).$$
On the field, dry values included, it reads
$$\pi_\theta(x_{1:N} \mid Y_{1:N}) = \pi_\theta(x_1 \mid Y_{1:N}) \prod_{n=2}^{N} \pi_\theta(x_n \mid x_{1:n-1}, Y_{1:N}).$$
A simulator draws each day from its factor. Cutting the memory at $L$ days,
$\pi_\theta(x_n \mid x_{n-L:n-1}, Y_{1:N})$, is an approximation that improves as $L$ grows.

**Each factor looks ahead.** It conditions on all the occurrences, those of the coming days included:
$$\pi_\theta(x_n \mid x_{1:n-1}, Y_{1:N}) \;\propto\; \varphi_D(x_n;\, \mu_n, S)\; \mathbf 1\{x_n \in A_n\}\; G_n(x_{1:n}),$$
$$G_n(x_{1:n}) = \Pr_\theta\big(X_{n+1} \in A_{n+1}, \dots, X_N \in A_N \mid x_{1:n}\big).$$
$G_n$ is the probability that the field follows the coming days' wet and dry pattern. A site that
is dry tomorrow pulls today's value there down toward its threshold.

**The forward simulator sets $G_n = 1$.** `simulate_latent_field` (Caroline's `simulate_iterative`)
draws $X_n \sim \mathcal N(\mu_n, S)$ truncated to $A_n$, its bounds coming from $Y_n$ alone. That is
the chain-rule factor with $G_n$ replaced by 1: it conditions each day on $Y_n$ where the chain rule
conditions on $Y_{1:N}$.
- **Exact only without temporal correlation.** $G_n = 1$ is right when $G_n$ does not depend on
  $x_n$, that is when the coming days' occurrences say nothing about today's field.
- **Not improved by $L$.** $L$ cuts the past, while $G_n$ is about the future.

Each day is then normalized by its own probability
$$P_n(x_{n-L:n-1}) = \Pr\big(\mathcal N(\mu_n, S) \in A_n\big),$$
which gives the forward draw the law
$$q_\theta(x_{1:N} \mid Y) = \prod_n \frac{\varphi_D(x_n;\, \mu_n, S)\, \mathbf 1\{x_n \in A_n\}}{P_n(x_{n-L:n-1})} \qquad\Longrightarrow\qquad q_\theta \;\propto\; \frac{\pi_\theta}{\prod_n P_n}.$$

**Two days, one site.** Correlation $\rho$; day 1 wet and day 2 dry, both at threshold $0$.
With $N = 2$ and $L = 1$ no memory is cut. The chain rule gives $X_1$ the factor
$G_1(x_1) = \Pr(X_2 < 0 \mid x_1) = \Phi\big(-\rho x_1 / \sqrt{1-\rho^2}\big)$; the forward draw sets it to 1.

| | Law of $X_1$ | Law of $X_2$ given $X_1$ |
|---|---|---|
| $\pi$ | $\varphi(x_1)\, \Phi\!\big(-\rho x_1 / \sqrt{1-\rho^2}\big)$ on $x_1 \ge 0$ | $\mathcal N(\rho x_1, 1-\rho^2)$ on $x_2 < 0$ |
| $q$ | $\varphi(x_1)$ on $x_1 \ge 0$ | $\mathcal N(\rho x_1, 1-\rho^2)$ on $x_2 < 0$ |

$G_1$ pulls $X_1$ down to the threshold under $\pi$. With $\rho = 0.8$:
$$E_\pi[X_1] = \frac{\dfrac{1}{2\sqrt{2\pi}} - \dfrac{k}{2\pi}\sqrt{\dfrac{\pi}{2(1+k^2)}}}{\dfrac14 - \dfrac{\arcsin\rho}{2\pi}} = 0.390, \qquad k = \frac{\rho}{\sqrt{1-\rho^2}},$$
while the forward draw gives $0.795$.

**Why not draw the chain-rule factors.** $G_n$ is an orthant probability in $D(N-n)$ dimensions,
still $LD = 370$ with the coming days cut at $L$, and it enters every draw of every day. The Gibbs
sweeps of section 6.3 avoid it.

**Effect on the fit.** The pairwise likelihood scores the forward field's pairs of days as less
dependent than they are. In replicate 1, given the true $z$:
- the fitted one-day-lag correlation at 0 km is 0.046, against 0.169 for the truth;
- the same-day correlation is right: 0.690 against 0.692 at 100 km;
- on the simulated field itself, the fitted $\theta$ beats the true $\theta$ by $34\,113$ in pairwise
  loglikelihood, so neither the optimizer nor the margins are the cause.

The paper's own simulations (`23precip_intensity/03_simulation.jl`) use the same forward simulator.

### 6.3 Gibbs sweeps

`simulate_latent_field_gibbs` starts from the forward draw. Each sweep then redraws every day from
its conditional law under $\pi_\theta$, given the $L$ previous and the $L$ next days:
$$\pi_\theta(x_n \mid x_{-n}) \;\propto\; \varphi_D(x_n;\, m_n, V)\; \mathbf 1\{x_n \in A_n\},$$
$$m_n = G\,\big[x_{n-L:n-1};\, x_{n+1:n+L}\big], \qquad G = C_{n,\rm nb}\, C_{\rm nb,nb}^{-1}, \qquad V = C_\theta(0) - G\, C_{{\rm nb},n},$$
where "nb" stands for the $2L$ neighbouring days.
- **No $G_n$.** The $L$ next days' values already lie in their own regions $A_{n+1}, \dots, A_{n+L}$,
  so each draw is truncated to $A_n$ alone.
- **Same law kept.** Each sweep leaves $\pi_\theta$ unchanged, so the field approaches $\pi_\theta$ as sweeps add up.
- **Cost.** By stationarity, $G$ ($D \times 2LD = 37 \times 740$) and $V$ are computed once,
  plus variants for the first and last $L$ days. Each draw is a 37-dimensional truncated normal,
  as in the forward pass, so a sweep costs about one forward pass (15–20 s).
- **In the code.** `simulate_latent_field_gibbs`, kept for comparison. `simulate` (bootstrap and
  `paper_figures_data.jl`) draws the field forward with `simulate_latent_field`, as the paper does.

**Checks.**
- **Small cases.** 1 day, 2 days, and fewer days than $L$ all run, and the constraints always hold.
  `sweeps = 0` returns the forward draw exactly.
- **Two days, one site, $\rho = 0.8$** (4000 runs, 2 standard errors $\approx 0.019$):

  | | Exact | Forward | Gibbs |
  |---|---|---|---|
  | $E[X_1]$ | 0.390 | 0.795 | 0.391 |
  | $E[X_2]$ | $-0.390$ | $-0.329$ | $-0.388$ |

- **Full size,** with the true $\theta$ and the thresholds of replicate 1. Define
  $\Delta = \ell(\hat\theta_{\rm fwd}) - \ell(\theta_{\rm true})$, where $\hat\theta_{\rm fwd}$ is the fit on the forward
  field of replicate 1. $\Delta < 0$ means the field favours the true $\theta$.

  | Occurrences | Field | $\Delta$ | Fitted one-day-lag correlation at 0 km |
  |---|---|---|---|
  | Thresholded Gaussian field | exact | $-27\,423$ | 0.172 |
  | Thresholded Gaussian field | forward | $-14\,309$ | |
  | Thresholded Gaussian field | Gibbs, 1 / 3 / 10 sweeps | $-28\,651$ / $-28\,638$ / $-30\,044$ | |
  | HMM (replicate 1) | forward | $+30\,849$ | 0.046 |
  | HMM (replicate 1) | Gibbs, 1 / 3 / 10 sweeps | $+18\,229$ / $+20\,918$ / $+16\,321$ | 0.101 (10 sweeps) |
  | True $\theta$ | | | 0.169 |

  The thresholded-Gaussian rows have an exact draw of $\pi_\theta$ as reference: there the
  sampler matches it after one sweep. On the HMM occurrences, one sweep also suffices, and it
  recovers about half of the missing lag-one correlation.

### 6.4 What remains: the estimator

The pairwise likelihood conditions each pair only on its own two occurrences:
$$\ell_{\rm pair}(\theta) = \sum_{(a,b)} \log f_\theta(x_a, x_b \mid y_a, y_b),$$
with $f_\theta$ the bivariate normal of correlation $\rho_\theta(h, u)$ restricted to the pair's
regions, the dry coordinates integrated out. Its score has mean zero only if $f_\theta$ is the law
of $(X_a, X_b)$ given $(y_a, y_b)$. Under the generator, that law averages over the other occurrences:
$$\mathcal L(X_a, X_b \mid y_a, y_b) = \sum_{y_{-ab}} \pi_{\theta,ab}(x_a, x_b \mid y)\; P_{\rm HMM}(y_{-ab} \mid y_a, y_b).$$

**When the occurrences are a thresholded Gaussian field,** $P(y) = P_\theta\big(X \in A(y)\big)$,
the normalization of $\pi_\theta$ cancels:
$$\frac{\varphi(x)\, \mathbf 1\{x \in A(y)\}}{P_\theta(A(y))} \cdot \frac{P_\theta(A(y))}{P_\theta(A_{ab})} \;\xrightarrow{\ \text{sum over } y_{-ab},\ \text{integrate } x_{-ab}\ }\; \frac{\varphi_2(x_a, x_b)\, \mathbf 1\{(x_a, x_b) \in A_{ab}\}}{P_\theta(A_{ab})} = f_\theta.$$

**With the HMM's occurrences,** $P_{\rm HMM}(y) \ne P_\theta(A(y))$, nothing cancels, and
$\hat\theta$ is biased even when $X \sim \pi_\theta$ exactly. In section 6.3, the thresholded-Gaussian
rows and the HMM rows differ only in the occurrences.

The same holds for the real-data fit: $\hat\theta$ is the pairwise pseudo-true value. Under this
model the estimator understates the temporal correlation. So the real one-day-lag correlation is
probably above the fitted 0.169.

### 6.5 Options

**(a) Simulate from $\pi_\theta$, keep the fit.** This is what the code does now.
- The generator becomes the model as written, the Gaussian field given the occurrences.
- The remaining bias is the estimator's under that model; the bootstrap is there to measure it.
  Report it, or correct for it:
  $$\hat\theta_{\rm bc} = 2\hat\theta - \overline{\hat\theta^{*}},$$
  with $\overline{\hat\theta^{*}}$ the mean of the bootstrap estimates. That correction is shaky
  when estimates sit on a bound, as $\beta$ and $\delta$ do.
- **Compare correlation functions, not parameters.** On an exact Gaussian field the fit put
  $\beta$ on its bound of 1 and still recovered the correlations (0.172 against 0.169). So
  $a, \beta, \delta$ are weakly identified one by one, while $C_\theta(h, u)$ is well identified.
  The bootstrap summaries should compare $C_{\hat\theta}(h, u)$ with $C_\theta(h, u)$ at a few $(h, u)$.

**(b) Keep the forward simulator as the definition, and fit to it.** Then $\theta$ indexes
$q_\theta$, not a Gaussian field. Write $x_n = (x^w_n, x^d_n)$ for the wet coordinates, observed
through the amounts, and the dry ones. The likelihood
$$L(\theta) = \int_{\{x^d < c\}} q_\theta(x^w, x^d \mid Y)\, dx^d$$
has about $0.56 \times 37 \times 18\,627 \approx 3.9\times10^5$ dimensions and does not factorize,
because the dry values of day $n$ enter $P_{n+1}, \dots, P_{n+L}$. The pairwise likelihood works
for $\pi_\theta$ because Gaussian marginals stay Gaussian; the factors $1/P_n$ break that for
$q_\theta$. Possible routes:
- **Indirect inference:** keep the pairwise estimate $\hat\beta$ as an auxiliary statistic and find
  $$\hat\theta = \arg\min_\theta \Big\| \hat\beta_{\rm data} - \frac1H \sum_{h=1}^H \hat\beta\big(X^{(h)}_\theta\big) \Big\|,$$
  or, cheaper, solve $\frac1H \sum_h \nabla_\beta \ell_{\rm pair}\big(\hat\beta_{\rm data};\, X^{(h)}_\theta\big) = 0$.
  It needs $H$ simulations per evaluation, with the same random numbers for every $\theta$,
  for the real data and again for every replicate.
- **Stochastic EM:** impute $x^d$ from $q_\theta(x^d \mid x^w, Y)$. That law is not Gaussian, so it
  needs Metropolis steps inside the Gibbs sampler.

**(c) An estimator consistent for (a).** This would condition each pair on all the occurrences,
which needs $P_\theta(A(Y))$, a $D \times N$-dimensional orthant probability. No cheap route is known.

---

## 7. Open points

1. `results/real_data_fit.jld2` is now the fit with the changes of section 3 (section 4.1). The
   replicate of section 4.2 was drawn from the earlier fit.
2. Choose (a), (a) with bias correction, or (b) for the latent field (section 6.5).
3. `MAXITER_SPATIAL` is now 20, down from 50: at about 27 s per iteration, that saves about 13 min
   per replicate, and the EM peaks by iteration 15.
4. The EGPD tail is too heavy (sections 3.2 and 4.1).
5. `fit_real_data.jl` runs the real-data fit when included and the truth file is missing. On a
   cluster array, every task would then start it and write the same file. Guarding the block
   with `abspath(PROGRAM_FILE) == @__FILE__` avoids that.
6. The scripts need SmoothPeriodicStatsModels 4.2, for `fit_θ!(…; verbose = false)`. The range
   M-step rewrite (section 1) waits for an SPSM release.
