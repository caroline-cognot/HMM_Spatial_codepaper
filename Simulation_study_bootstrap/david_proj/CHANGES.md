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
4. the latent field of the amounts: its simulation and its fit rest on two approximations, whose
   limits section 6 sets out. Section 8 suggests how to correct them.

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

As in section 8.3, $a, \beta, \delta$ are weakly identified one by one while $C_\theta(h, u)$ is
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

### 4.3 The bootstrap

On 2026-12-07 the bootstrap had 505 replicates with the forward latent field (`results/bootstrap/`)
and 45 with Gibbs sweeps, 3 per simulation (`results/bootstrap_gibbs/`, seeds 1–45). The two draws
of a seed share their states $z$ and occurrences $Y$ and differ only by the field.
`plots/bootstrap_analysis.jl` compares the forward replicates with the truth, and
`plots/comparison_forward_gibbs.jl` compares the two simulators. The states of each refit are
matched to the true ones by the permutation that maximizes the days where $\hat z = z$.

- **HMM: recovered.**
  - The refits' curves $Q^{(t)}$, $\lambda$ and $\rho^{(t)}$ have their medians on the truth, which
    lies within their 95% bands.
  - $\hat z$ agrees with $z$ on 85.8% of days (71.9–86.4% for 95% of the replicates). In 12
    replicates the refit swaps states 2 and 3.
  - 77 of the 505 EM runs peak at their last iteration, 20.
- **Margins: recovered, except the tail.**
  - Given $z$, the median absolute errors of the curves over all the stations are 0.02 for $p$,
    0.47 mm for $\sigma$ and 0.14 for $\kappa$. They are the same with both simulators.
  - $\xi$ is barely identified: its 95% bands cover most of $[0, 1]$.
  - A few fits degenerate in the driest state ($k = 4$) at Poitiers, Tours and Bourges. There
    $\xi \to 0$ and $\sigma$ exceeds 100 mm on some days, up to $10^{11}$ mm, against at most 11 mm in
    the truth. This affects 2 to 4 of the $45 \times 37 \times 4$ fitted margins per column below.
- **Latent field: recovered within a day, not across days.** Median and 2.5–97.5% quantiles over
  the 45 seeds of both simulators:

  | | True | Forward, given $z$ | Gibbs, given $z$ | Forward, given $\hat z$ | Gibbs, given $\hat z$ |
  |---|---|---|---|---|---|
  | $c$ (km) | 301 | 294 [279, 305] | 290 [276, 298] | 276 [268, 288] | 273 [261, 284] |
  | $\nu$ | 0.463 | 0.468 [0.453, 0.483] | 0.469 [0.459, 0.488] | 0.479 [0.464, 0.495] | 0.482 [0.468, 0.499] |
  | $C(0\ \text{km}, 1\ \text{day})$ | 0.172 | 0.044 [0.033, 0.052] | 0.086 [0.072, 0.096] | 0.038 [0.027, 0.054] | 0.075 [0.062, 0.087] |

  - **Within a day,** $C(h, 0)$ is recovered given $z$. Given $\hat z$, the range $c$ comes out 8% short.
  - **Across days,** the forward bootstrap fits a quarter of the true one-day correlation and the
    Gibbs one half. Gibbs fits a higher value than forward in all 45 pairs. Sections 6.2 to 6.4
    explain the two shortfalls.
  - **The parameters one by one** are far from the truth and often on a bound. Over the 505 forward
    replicates given $z$, the medians are $\beta = 7\times10^{-4}$ (true 0.87) and $\delta = 7.3$ (true 0.75).
    $\alpha$ is within 1% of its bound 1 in 118 replicates, and $\delta$ within 1% of its bound 10 in 70.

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

## 6. The latent field: limits of the current method

The bootstrap (section 4.3) recovers the HMM, its simulation and its Viterbi path. It also
recovers the margins, except their tail. The latent field is recovered within a day but not across
days. Both its simulation and its fit condition the field on only part of the occurrences:

| | Conditions the field on | Drops | Cost in $C(0\ \text{km}, 1\ \text{day})$, true 0.172 |
|---|---|---|---|
| Forward simulator (6.2) | the day's occurrences $Y_n$ and the field of the $L$ previous days | $G_n$: the coming days' occurrences | 0.044 instead of 0.086 with Gibbs sweeps (6.3) |
| Pairwise likelihood (6.4) | the pair's two occurrences $y_a, y_b$ | $G_{ab}$: all the other occurrences | 0.086 with Gibbs fields |

Both treat the occurrences they drop as if the field itself had drawn them. Section 8 suggests corrections.

### 6.1 The model

- **Latent field.** $X_n \in \mathbb R^D$ is the field on day $n$: centred, stationary, Gaussian, unit
  variance, with $\operatorname{Cov}(X_{s,n}, X_{s',n+u}) = C_\theta(h_{ss'}, u)$, where $h_{ss'}$ is the
  distance between the sites and $C_\theta$ the Gneiting–Matérn correlation
  $$C_\theta(h, u) = \psi(u)^{-(\delta + \beta)}\, \mathcal M_\nu\!\Big(\frac{h}{c\, \psi(u)^{\beta/2}}\Big), \qquad \psi(u) = 1 + (u/a)^{2\alpha},$$
  where $\mathcal M_\nu$ is the Matérn correlation of smoothness $\nu$.
- **Occurrences.** $Y$ comes from the HMM. Site $s$ is wet on day $n$ when $X_{s,n} \ge c_{s,n}$,
  with $c_{s,n} = \Phi^{-1}(p^{\rm dry}_{s,n})$. So $Y_n$ tells, at each site, on which side of its
  threshold the field lies. $A_n(Y_n)$ is the set of the fields of day $n$ that agree with $Y_n$:
  $$A_n(Y_n) = \big\{x \in \mathbb R^D :\ x_s \ge c_{s,n} \text{ where } Y_{s,n} = 1,\ x_s < c_{s,n} \text{ where } Y_{s,n} = 0\big\} = \prod_s A_{s,n}(Y_{s,n}),$$
  with $A_{s,n}(1) = [c_{s,n}, \infty)$ at a wet site and $A_{s,n}(0) = (-\infty, c_{s,n})$ at a dry one.
  With two sites, the first wet and the second dry, $A_n(1, 0)$ is the quarter plane $\{x_1 \ge c_1,\ x_2 < c_2\}$.
  For a site-day $a = (s, n)$ with occurrence $y_a = Y_{s,n}$, $A_a(y_a)$ is its half-line; for the
  whole sequence, $A(Y) = A_1(Y_1) \times \dots \times A_N(Y_N)$. The thresholds also depend on the
  states, which are given throughout (see below).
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

**The day given its $L$ previous days.** Write $C_\theta(u) = \big[C_\theta(h_{ss'}, u)\big]_{s,s'}$ for the
$D \times D$ covariance at lag $u$, and $\bar x_n = [x_{n-1}; \dots; x_{n-L}] \in \mathbb R^{LD}$ for the
$L$ previous days, most recent first. By stationarity, $(X_n, \bar X_n)$ is a centred Gaussian vector
with covariance
$$\begin{pmatrix} C_\theta(0) & C_{\rm cross} \\ C_{\rm cross}^\top & C_{\rm past} \end{pmatrix}, \qquad C_{\rm cross} = \operatorname{Cov}(X_n, \bar X_n) = \big[C_\theta(1)\ \cdots\ C_\theta(L)\big], \qquad C_{\rm past} = \operatorname{Cov}(\bar X_n) = \big[C_\theta(|i - j|)\big]_{i,j=1}^{L}.$$
$C_{\rm cross}$ is $D \times LD$, and $C_{\rm past}$ is $LD \times LD$ and block Toeplitz. Conditioning a
Gaussian vector on part of it gives
$$X_n \mid \bar X_n = \bar x_n \;\sim\; \mathcal N(\mu_n, S), \qquad \mu_n = W \bar x_n, \qquad W = C_{\rm cross}\, C_{\rm past}^{-1}, \qquad S = C_\theta(0) - W\, C_{\rm cross}^\top.$$
- **$W$** ($D \times LD$) regresses the day on its $L$ previous days. **$S$** is the covariance of what
  the regression leaves, the part of the day's field that the past does not predict.
- **The same for every day.** $W$ and $S$ do not depend on $n$. The first $L$ days use their $n - 1$
  previous days: day 1 has $\mu_1 = 0$ and $S = C_\theta(0)$.
- **In the code,** `regressions` in `simulate_latent_field`: `W = cross / past`, `S = C[1] - W * cross'`.

**The memory cut.** The Gaussian density factors exactly day by day,
$\varphi(x_{1:N}) = \prod_n \varphi(x_n \mid x_{1:n-1})$, where $\varphi$ denotes the field's Gaussian
densities, marginal or conditional. Keeping $L$ days of memory,
$\varphi(x_n \mid x_{1:n-1}) \approx \varphi(x_n \mid \bar x_n) = \varphi_D(x_n;\, \mu_n, S)$. This drops what
the days before $n - L$ tell about $x_n$ beyond the $L$ days in between. So
$$\varphi(x_{1:N}) \approx \prod_n \varphi_D(x_n;\, \mu_n, S), \qquad \pi_\theta(x_{1:N} \mid Y) \;\propto\; \prod_n \varphi_D(x_n;\, \mu_n, S)\; \mathbf 1\{x_n \in A_n\}.$$
This is the model's law of the field, on the real data and in the bootstrap. The forward
simulator (6.2) and the pairwise likelihood (6.4) approximate it.

### 6.2 What the forward simulator draws

**The chain rule.** Day by day, the rain-field likelihood factors exactly:
$$\ell(R^+_{1:N} \mid Y_{1:N}) = \ell(R^+_1 \mid Y_{1:N}) \prod_{n=2}^{N} \ell(R^+_n \mid R^+_{1:n-1}, Y_{1:N}).$$
On the field, dry values included, it reads
$$\pi_\theta(x_{1:N} \mid Y_{1:N}) = \pi_\theta(x_1 \mid Y_{1:N}) \prod_{n=2}^{N} \pi_\theta(x_n \mid x_{1:n-1}, Y_{1:N}).$$
A simulator draws each day from its factor. Cutting the memory at $L$ days,
$\pi_\theta(x_n \mid x_{n-L:n-1}, Y_{1:N})$, is an approximation that improves as $L$ grows.

**Each factor looks ahead.** It conditions on all the occurrences, those of the coming days included.
To see it, fix the past $x_{1:n-1}$. As a function of $x_n$, the conditional density is proportional
to the joint density of the days up to $n$:
$$\pi_\theta(x_n \mid x_{1:n-1}, Y_{1:N}) = \frac{\pi_\theta(x_{1:n} \mid Y_{1:N})}{\pi_\theta(x_{1:n-1} \mid Y_{1:N})} \;\propto\; \pi_\theta(x_{1:n} \mid Y_{1:N}).$$
That joint density integrates the coming days out of $\pi_\theta$. Split the Gaussian density into past
and future, $\varphi(x_{1:N}) = \varphi(x_{1:n})\, \varphi(x_{n+1:N} \mid x_{1:n})$, which is exact:
$$\pi_\theta(x_{1:n} \mid Y_{1:N}) \;\propto\; \varphi(x_{1:n}) \prod_{m \le n} \mathbf 1\{x_m \in A_m\}\; \underbrace{\int \varphi(x_{n+1:N} \mid x_{1:n}) \prod_{m > n} \mathbf 1\{x_m \in A_m\}\, dx_{n+1:N}}_{G_n(x_{1:n})}.$$
The integral is
$$G_n(x_{1:n}) = \Pr_\theta\big(X_{n+1} \in A_{n+1}, \dots, X_N \in A_N \mid x_{1:n}\big), \qquad G_N = 1,$$
the probability, under the Gaussian field, that the coming days follow their wet and dry pattern
given the field up to day $n$. Finally, with the memory cut of 6.1,
$\varphi(x_{1:n}) = \varphi(x_{1:n-1})\, \varphi_D(x_n;\, \mu_n, S)$. The factors of $x_{1:n-1}$ alone,
the past days' indicators included, are constants. So
$$\pi_\theta(x_n \mid x_{1:n-1}, Y_{1:N}) = \frac{\varphi_D(x_n;\, \mu_n, S)\; \mathbf 1\{x_n \in A_n\}\; G_n(x_{1:n})}{G_{n-1}(x_{1:n-1})}.$$
- **Where the occurrences enter.** $Y_n$ through $\mathbf 1\{x_n \in A_n\}$, and the coming days'
  $Y_{n+1:N}$ through $G_n$. The past occurrences $Y_{1:n-1}$ enter through the past values, in $\mu_n$.
- **The normalization is $G_{n-1}$.** Integrating the numerator over $x_n$ gives
  $\Pr_\theta(X_n \in A_n, \dots, X_N \in A_N \mid x_{1:n-1}) = G_{n-1}(x_{1:n-1})$.
- **Check.** The product of the factors telescopes, $\prod_n G_n / G_{n-1} = G_N / G_0 = 1 / P_\theta(A(Y))$,
  since $G_0 = \Pr_\theta(X \in A(Y))$. It gives back $\pi_\theta = \varphi\, \mathbf 1\{x \in A(Y)\} / P_\theta(A(Y))$.
- **The pull.** $G_n$ depends on $x_n$ because the coming days' means do. If a site is dry tomorrow,
  $G_n$ is larger where today's value there is low, which pulls that value down toward its threshold.

**The forward simulator sets $G_n = 1$.** `simulate_latent_field` (Caroline's `simulate_iterative`)
draws $X_n \sim \mathcal N(\mu_n, S)$ truncated to $A_n$, its bounds coming from $Y_n$ alone. That is
the chain-rule factor with $G_n$ replaced by 1: it conditions each day on $Y_n$ where the chain rule
conditions on $Y_{1:N}$.
- **Exact only without temporal correlation.** $G_n = 1$ is right when $G_n$ does not depend on
  $x_n$, that is when the coming days' occurrences say nothing about today's field.
- **Not improved by $L$.** $L$ cuts the past, while $G_n$ is about the future.

With $G_n$ set to 1, the normalization $G_{n-1}$ becomes the day's own probability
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
- **Bootstrap,** 45 seeds with 3 sweeps (section 4.3). Given $z$, the fitted one-day-lag
  correlation is 0.086 with Gibbs against 0.044 forward, a third of the way to 0.172. The rest of
  the gap is the estimator's (6.4).

### 6.4 What the pairwise likelihood drops

**The exact likelihood.** Given the occurrences, the field's loglikelihood is, up to the Jacobian $J$,
$$\ell(\theta) = \log \int_{\{x^d < c\}} \varphi_\theta(x^w, x^d)\, dx^d \;-\; \log P_\theta\big(A(Y)\big),$$
where $P_\theta(A(Y)) = \Pr_\theta\big(X \in A(Y)\big)$ is the probability that the field follows the
whole wet and dry pattern. That is an orthant probability in $DN$ dimensions. Neither term can be
computed, hence a pairwise likelihood.

**The exact law of a pair.** Take a pair of site-days $a = (s, n)$ and $b = (s', n')$. Integrating
$\pi_\theta(\cdot \mid Y)$ over all the other site-days gives
$$\pi_{\theta,ab}(x_a, x_b \mid Y) = f_\theta(x_a, x_b \mid y_a, y_b)\, \frac{G_{ab}(x_a, x_b)}{E_{f_\theta}[G_{ab}]}, \qquad G_{ab}(x_a, x_b) = \Pr_\theta\big(X_{-ab} \in A_{-ab} \mid x_a, x_b\big),$$
with
$$f_\theta(x_a, x_b \mid y_a, y_b) = \frac{\varphi_2(x_a, x_b;\, \rho_\theta)\, \mathbf 1\{(x_a, x_b) \in A_a \times A_b\}}{P_\theta(A_a \times A_b)}, \qquad \rho_\theta = C_\theta(h_{ab}, u_{ab}),$$
the bivariate normal restricted to the pair's own two regions. $X_{-ab}$ and $A_{-ab}$ are the field
and the regions of all the other site-days, so $G_{ab}$ is the probability that every other site-day
follows its occurrence, given the pair's two values. It plays for the pair the role
$G_n$ plays for a simulated day (6.2).

**What the code computes.** `pairwise_loglikelihood` sums $\log f_\theta$ over the pairs, with the
pair's dry values integrated over their regions. It thus replaces $G_{ab}$ by a constant: each pair
is conditioned on its own two occurrences only. This is more than a wrong normalization, because
$G_{ab}$ depends on the pair's values. A site that is dry the next day, for instance, pulls the
pair's value down toward its threshold.

**Where it shows: the score.** Write $\psi_{ab} = \nabla_\theta \log \varphi_2(X_a, X_b;\, \rho_\theta)$
for the Gaussian score of a pair. The regions do not depend on $\theta$, so
$$\nabla \ell_{\rm pair} = \sum_{(a,b)} \Big( E_{f_\theta}\big[\psi_{ab} \mid x^w_{ab}\big] - E_{f_\theta}\big[\psi_{ab}\big] \Big).$$
The first term averages the pair's dry values given its wet ones. The second is the gradient of
the normalization $\log P_\theta(A_a \times A_b)$. By Fisher's identity, the exact score has the
same form, with the whole field's density and the field given all the occurrences:
$$\nabla \ell = E_{\pi_\theta}\big[\nabla_\theta \log \varphi_\theta(X) \mid x^w, Y\big] - E_{\pi_\theta}\big[\nabla_\theta \log \varphi_\theta(X) \mid Y\big].$$
The approximation is to take the expectations under $f_\theta$, the pair given its two occurrences,
instead of $\pi_\theta(\cdot \mid Y)$, the field given all of them:
- **wet–wet pairs:** the first term is $\psi_{ab}$ itself, so only the normalization's term is wrong;
- **pairs with a dry site:** the dry value is also averaged given the pair's wet value alone,
  instead of all the wet values and occurrences;
- **dry–dry pairs:** both terms are equal, so these pairs add nothing, although the neighbouring
  wet values constrain them under $\pi_\theta$.

**When the pairwise likelihood is exact.** If the field itself drew the occurrences,
$P(y) = P_\theta\big(X \in A(y)\big)$, then averaging over the other occurrences removes $G_{ab}$:
$$\frac{\varphi(x)\, \mathbf 1\{x \in A(y)\}}{P_\theta(A(y))} \cdot \frac{P_\theta(A(y))}{P_\theta(A_{ab})} \;\xrightarrow{\ \text{sum over } y_{-ab},\ \text{integrate } x_{-ab}\ }\; \frac{\varphi_2(x_a, x_b)\, \mathbf 1\{(x_a, x_b) \in A_{ab}\}}{P_\theta(A_{ab})} = f_\theta.$$
$f_\theta$ is then the pair's law given its two occurrences, and the pairwise score has mean zero.
With the HMM's occurrences, $P_{\rm HMM}(y) \ne P_\theta(A(y))$, nothing cancels, and $\hat\theta$ is
biased even when $X \sim \pi_\theta$ exactly. In section 6.3, the thresholded-Gaussian rows and the
HMM rows differ only in the occurrences.

**Why it holds within a day but not across days.** Given its state $z_n$ and the previous day, the
HMM draws a day's occurrences as a thresholded Gaussian vector (`SpatialBernoulli`):
- site $s$ is wet when a Gaussian value exceeds $\Phi^{-1}(p^{\rm dry}_{s,n})$, which is the
  field's own threshold;
- those values have correlation $\exp(-h/\rho^{(t)}_k)$, close to $C_\theta(h, 0)$: at 100 km,
  0.59–0.75 for $\rho$ between 190 and 350 km, against 0.69 for $C_\theta(100, 0)$.

So within a day, the HMM's occurrences are nearly those the field would draw, the case where
$G_{ab}$ averages out. Across days, the HMM links the occurrences through its states and each site's
previous day, not through $C_\theta(h, u \ge 1)$. The field would draw other patterns from day to day.
The bootstrap shows this split (section 4.3): $C(h, 0)$ is recovered, while $C(0, 1)$ is halved even
with Gibbs fields.

**On the real data.** The same holds there: $\hat\theta$ is the pairwise pseudo-true value. Under
this model the estimator understates the temporal correlation, so the real one-day-lag
correlation is probably above the fitted 0.169.

---

## 7. Open points

1. `results/real_data_fit.jld2` is now the fit with the changes of section 3 (section 4.1). The
   replicate of section 4.2 was drawn from the earlier fit.
2. Choose how to simulate and fit the latent field (section 8).
3. `MAXITER_SPATIAL` is now 20, down from 50: at about 27 s per iteration, that saves about 13 min
   per replicate. The EM of replicate 1 peaked by iteration 15, but 77 of the 505 bootstrap EM
   runs peak at iteration 20, the last (section 4.3).
4. The EGPD tail is too heavy (sections 3.2 and 4.1), and a few bootstrap margins degenerate in
   the driest state (section 4.3).
5. `fit_real_data.jl` runs the real-data fit when included and the truth file is missing. On a
   cluster array, every task would then start it and write the same file. Guarding the block
   with `abspath(PROGRAM_FILE) == @__FILE__` avoids that.
6. The scripts need SmoothPeriodicStatsModels 4.2, for `fit_θ!(…; verbose = false)`. The range
   M-step rewrite (section 1) waits for an SPSM release.

---

## 8. Suggestions

Sections 8.1 to 8.4 concern the latent field (section 6) and 8.5 the margins. 8.1 and 8.2 together
make the simulation and the fit follow the same model, $\pi_\theta(\cdot \mid Y)$. 8.4 instead keeps
the paper's forward simulator as the model.

### 8.1 Simulate with Gibbs sweeps

`simulate_latent_field_gibbs` draws the model as written, $\pi_\theta(\cdot \mid Y)$. One sweep is enough
on thresholded-Gaussian occurrences (6.3). A sweep costs about one forward pass, 15–20 s, which is
small next to the 50 min of a replicate. The bootstrap then measures the estimator alone: with
Gibbs fields it fits 0.086 for $C(0\ \text{km}, 1\ \text{day})$, against 0.044 with forward fields
(4.3). The paper's simulations draw forward (6.2): keeping that makes $q_\theta$, the forward law,
the paper's model, and then 8.4 applies.

### 8.2 Fit: take the pairs' expectations under the field given all the occurrences

Keep the pairs, but take both expectations of their score under $\pi_\theta(\cdot \mid Y)$, as the exact
score does (6.4):
$$g(\theta) = \sum_{(a,b)} \Big( E_\theta\big[\psi_{ab} \mid x^w, Y\big] - E_\theta\big[\psi_{ab} \mid Y\big] \Big) = 0.$$
- **Unbiased whatever the law of the occurrences.** Given $Y$, the first term averages to the second
  at the true $\theta$, so $E[g(\theta_0) \mid Y] = 0$, with the HMM's occurrences as with any others.
  $g$ is the exact score of Fisher's identity, with the field's Gaussian log-density replaced by
  the sum of its pairs'.
- **What changes from the pairwise likelihood.** For wet–wet pairs, only the subtracted term, the
  normalization's, now under $\pi_\theta(\cdot \mid Y)$ instead of the pair's own truncated normal. For
  pairs with a dry site, the dry values are averaged given all the wet values and occurrences. Dry–dry
  pairs now count.
- **Second moments only.** $\psi_{ab}$ is affine in $x_a x_b$ and $x_a^2 + x_b^2$:
  $$\psi_{ab} = \nabla_\theta \rho \left[\frac{\rho}{1 - \rho^2} + \frac{(1 + \rho^2)\, x_a x_b - \rho\,(x_a^2 + x_b^2)}{(1 - \rho^2)^2}\right], \qquad \rho = C_\theta(h_{ab}, u_{ab}).$$
  So $g$ matches, pair by pair, the field's second moments given the data with those the model
  gives from the occurrences alone. The density of the whole field is never needed.
- **Two Gibbs chains give the expectations.** The sampler of 6.3 draws $\pi_\theta(x \mid Y)$. The same
  sweeps with the wet values held at their data values draw $\pi_\theta(x^d \mid x^w, Y)$.
- **Solving by stochastic approximation** (Robbins–Monro, or SAEM). Start from the pairwise estimate.
  At iteration $k$, run one sweep of each chain at $\theta_k$, each started from its previous state,
  then set $\theta_{k+1} = \theta_k + \gamma_k\, \hat I^{-1} g(\theta_k)$. Here $\gamma_k$ are decreasing
  steps and $\hat I$ is, for instance, the information of the pairwise likelihood. An iteration costs
  about two forward passes. A few hundred iterations, which is a guess, would take hours per fit:
  affordable on the real data, heavy for every replicate.
- **Checks.** On thresholded-Gaussian occurrences, where the pairwise likelihood is exact, $g$ should
  give its estimate (0.172, 6.3). On the HMM's occurrences with Gibbs fields, it should recover
  $C(0\ \text{km}, 1\ \text{day}) = 0.172$, where the pairwise fit gives 0.086.

### 8.3 Cheaper, partial corrections

- **Condition each pair on a window of occurrences,** such as its two sites on the days around it.
  The pair's term becomes a ratio of orthant probabilities in a few dimensions, computed by
  quasi-Monte-Carlo as for `SpatialBernoulli`. $G_{ab}$ is then approximated within the window
  instead of by a constant. This should shrink the temporal bias by an unknown amount, at a
  higher cost per pair.
- **Correct by simulation (indirect inference).** Only the temporal part is biased (4.3). So search
  $a, \alpha, \beta, \delta$, or a single temporal scale, for the $\theta$ whose Gibbs simulations, refitted
  by the pairwise likelihood, give on average the real-data estimate. Compare correlation
  functions $C_\theta(h, u)$, not parameters: $a, \beta, \delta$ are weakly identified one by one. On
  an exact Gaussian field, the fit put $\beta$ on its bound of 1 and still recovered the correlations,
  0.172 against 0.169. The one-step correction $\hat\theta_{\rm bc} = 2\hat\theta - \overline{\hat\theta^{*}}$,
  with $\overline{\hat\theta^{*}}$ the mean of the bootstrap estimates, is shaky: the estimates sit on
  bounds, and the bias is not additive, since the Gibbs bootstrap halves $C(0, 1)$.
- **At least, report the bias** from the bootstrap: the real one-day-lag correlation is probably
  above the fitted 0.169 (6.4).

### 8.4 Keep the forward simulator as the model

Then $\theta$ indexes $q_\theta$, not a Gaussian field. Write $x_n = (x^w_n, x^d_n)$ for the wet
coordinates, observed through the amounts, and the dry ones. The likelihood
$$L(\theta) = \int_{\{x^d < c\}} q_\theta(x^w, x^d \mid Y)\, dx^d$$
has about $0.56 \times 37 \times 18\,627 \approx 3.9\times10^5$ dimensions and does not factorize,
because the dry values of day $n$ enter $P_{n+1}, \dots, P_{n+L}$. The pairwise likelihood suits
$\pi_\theta$ better because Gaussian marginals stay Gaussian; the factors $1/P_n$ break that for
$q_\theta$. Possible routes:
- **Indirect inference:** keep the pairwise estimate $\hat\beta$ as an auxiliary statistic and find
  $$\hat\theta = \arg\min_\theta \Big\| \hat\beta_{\rm data} - \frac1H \sum_{h=1}^H \hat\beta\big(X^{(h)}_\theta\big) \Big\|,$$
  or, cheaper, solve $\frac1H \sum_h \nabla_\beta \ell_{\rm pair}\big(\hat\beta_{\rm data};\, X^{(h)}_\theta\big) = 0$.
  It needs $H$ simulations per evaluation, with the same random numbers for every $\theta$,
  for the real data and again for every replicate.
- **Stochastic EM:** impute $x^d$ from $q_\theta(x^d \mid x^w, Y)$. That law is not Gaussian, so it
  needs Metropolis steps inside the Gibbs sampler.

### 8.5 Margins: guard the tail

The degenerate fits of section 4.3 have $\xi \to 0$ with $\sigma$ in the thousands of millimetres, in the
driest state, where the stations have the fewest wet days. The shrinkage toward the pooled
margins of section 3.2 (`SHRINKAGE_ξ`) or bounds on the coefficients of $\xi$ and $\sigma$ would prevent
them. At least, flag the fits whose $\sigma$ exceeds 100 mm on some day.
