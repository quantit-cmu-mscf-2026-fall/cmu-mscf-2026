# Validation: deciding whether a candidate is real

Every candidate the project generates, whether hand-written, agent-proposed or
produced by a sweep, is judged by the same procedures, so "we found something"
means the same thing no matter who or what found it. This page is the contract
those procedures share. It grows one module at a time; the table at the bottom
says what exists today.

## The input: a performance matrix

Every method takes the same input: **one per-period performance series per
candidate**, side by side (dates x candidates, a pandas DataFrame, columns named
by candidate). Methods that work on p-values take a Series of p-values indexed by
candidate name.

The series can be whatever your pipeline scores candidates on, as long as it is
one number per period and higher is better:

- **Strategy returns**, the default. From a `SyntheticPanel`:
  `backtest.candidate_returns(panel)`. From your own signals: run each through
  `backtest.run_backtest` and put the series side by side, dropping the first
  (untraded) date.
- **Information coefficient**: a per-date rank IC per candidate, as the Alpha-GPT
  pipeline computes, is already this shape.
- **Anything else per-period**: long-short spread returns, excess returns over a
  benchmark.

The methods resample, split and test these series over time; they never see
signals, prices or summary rows. So the direction is one way: strategy and
generation code produce the matrix and hand it over, and validation never calls
back into them. A new pipeline plugs in by producing this matrix, without
changing anything here. Say in your results which kind of series you passed; a
Sharpe ratio of an IC series is an information ratio, not a strategy Sharpe.

Generated with known truth, for testing: `synth.make_return_matrix(...)`.

## The rule every method follows

A method ships with two kinds of test, run on data where the truth is known:

1. **Null calibration.** On a matrix with no real candidates it says "nothing
   here" at the rate it promises (for example, at most alpha of the time). A
   procedure that cannot return "nothing" is a ranking, not a validation.
2. **Power.** On a matrix with planted candidates it finds them.

Both run on the harder cases as well as the easy one, because real candidate
returns are not IID normal and not independent of each other:

| `make_return_matrix` option | What it breaks |
|---|---|
| `rho` (pairwise correlation) | "independent trials": BH's guarantee, Bonferroni's power, the trial count in the deflated Sharpe ratio |
| `ar1` (autocorrelation) | the IID standard error of the Sharpe ratio |
| `t_df` (fat tails) | normal-theory p-values |
| `garch` (volatility clustering) | any resampling that shuffles single days |

Each option keeps every column's mean and volatility where you set them, so a
null candidate stays exactly null whatever else is switched on.

## Trial counts

Every correction depends on how many candidates were tried. That number comes
from the run ledger (`capstone.runlog`), not from an argument someone typed:
log every trial before looking at its result.

**What counts as a trial:** every candidate whose performance anyone, or any
agent, has seen. That includes parameter variants, candidates that were
discarded, and every iteration inside an agent's search. An idea that never
produced a performance number is not a trial. Counts accumulate across rounds
of a search, because each round is chosen knowing the earlier results. The
deflated Sharpe ratio needs this full count and the spread of Sharpe ratios
across all of it (Bailey & López de Prado 2014).

## Graded evidence, not one yes/no

A candidate is not "real" because one procedure said so. Every correction here
also returns a graded score, the level at which it would first call the
candidate real, and `evaluate.evidence_profile` puts them side by side:

| Column | Level at which it is called real | Valid when |
|---|---|---|
| `holm` | family-wise error (any false call) | any dependence |
| `by` | false-discovery rate | any dependence |
| `bh` | false-discovery rate | positive dependence: one-sided p-values of positively correlated candidates |
| `q` (Storey) | estimated false-discovery rate | independent candidates only |
| `lfdr` (Efron) | probability this candidate is null; 0.2 is the usual line | correlated candidates, 200 or more; answers "stands out from the rest" |

Lower is stronger in every column. Feed it one-sided p-values
(`sharpe_test(...).pvalue_greater`): only positive Sharpe ratios are
discoveries, and one-sided tests are the case BH's guarantee covers. Never
decide on `q` for correlated candidates; the share-of-nulls estimate behind it
collapses when candidates move together, and it calls false discoveries more
than twice as often as BH does (`tests/test_evaluate.py`).

`lfdr` is the fix for that problem, with a change of question. It estimates the
null from the bulk of the candidates (`evaluate.empirical_null`), so a shared
factor moves the null along with them: all-null sets flag something as often at
pairwise correlation 0.5 as at 0 (2-5% of sets at 200 candidates), and with
planted signals under correlation it finds more of them than BH at 10% while
keeping the false-discovery proportion under about 7%. But against an estimated
null, "real" means **better than the other candidates**: an edge every candidate
shares becomes part of the null. Use `bh` or `by` for "is the Sharpe above zero
at all". On independent candidates `lfdr` is the more conservative of the two
(for example, 0.19 against BH's 0.49 of signals found when 10% were real at
shift 2.5). It is NaN below 200 candidates, where the null can't be estimated,
which covers most single batches of 50-200.

Strongly negative candidates suppress real positive ones: one density fit has
to serve both tails, and five candidates at z = -4 cut the call rate of five
planted at z = +4 from 0.80 to 0.19 (300 candidates). Keep one orientation per
hypothesis rather than feeding a signal and its sign-flipped twin. A few extreme
z-scores, such as a p-value of 0 from a leaky backtest, are kept out of the fit
(though still scored), so they don't move anyone else's `lfdr`.

Its role is a **graded score**, reported next to the gate, not a gate: the
stage-1 gate stays BH-based unless calibration shows `lfdr` finds more real
signals at our base rate. Feed it every candidate a search produced, or one
search-adjusted p-value per hypothesis family, never only the winners: a null
estimated from selected winners is shifted up, and real candidates then look
ordinary.

## A staged funnel

Strictness is spent where a mistake costs money, not at the first look. A
loose early stage is safe because the final stage tests the survivors on a
holdout that nothing before it has seen. Stages 1–3 share the search period
(#43); the holdout is what protects the end-to-end result.

| Stage | Question | Gate (proposed in [`validation/framework.md`](validation/framework.md)) |
|---|---|---|
| 1. Screen | Worth a closer look? | BH across hypothesis families on each family's search-adjusted p-value |
| 2. Robustness | Does it survive other lags, costs and sub-periods? Is the search overfit? | None: graded checks only |
| 3. Incremental value | Does it add anything beyond known factors and signals already held? | Spanning alpha (`spanning.factor_alpha`; in `run_gate` when the config registers a factor frame) |
| 4. Final decision | Allocate capital? | BH across the survivors' holdout p-values, the holdout looked at once |
| 5. Incubation | Does it work live? | Small live or paper capital |

Every stage's score and threshold is fixed before the candidates are scored.
Choosing the procedure or threshold after seeing results is multiple testing
of its own. Thresholds are set by simulating the whole pipeline on candidate
sets with known truth, to a flat 10% end-to-end false-discovery rate (#50,
Q5), not left at textbook defaults. `validation/framework.md` gives each
method its role and records the thresholds and the evidence for them.

## Decisions the stages depend on

Proposed 2026-09-29; holdout dates fixed 2026-10-05. These are fixed before any
agent generates candidates; changing one later means re-running every candidate
scored under the old one.

**Holdout period.** Language models can reproduce market history from before
their training cutoff, even when told not to (Glasserman & Lin 2023; Sarkar &
Vafa 2024). A holdout guards against search overfitting but not against the
model's memory of the period it covers.

The agents run on Claude Opus 5 (`claude-opus-5`, a pinned snapshot; training
cutoff May 2026; set in `config/factors.toml`). The data is CRSP from
1990-01-02 to 2025-12-31, and no new data is coming while this is built, so
all of it predates the cutoff. The split (decided 2026-10-05):

| Period | Dates | Who sees it |
|---|---|---|
| Search | 1990-01-02 to 2020-12-31 | Agents and stages 1-3 |
| Holdout | 2021-01-01 to 2025-12-31 | The final stage only, looked at once |

The holdout's first day is `capstone.gate.HOLDOUT_OPENS`: the gate refuses a
real-data config whose search period reaches it.

Five years rather than three because at 95% confidence (normal returns) an
annual Sharpe of 1.0 needs about 2.7 years to tell from zero, 0.75 about 4.8
and 0.5 about 11: five years can confirm 0.75 and up, three only about 1 and
up. Since the holdout predates the cutoff, the model may remember it: a
candidate that passes is not established against memorisation, and results
should say so. Changing the agents' model means deciding these dates again.

**Trading costs.** Candidates are scored net of costs from stage 1, with gross
returns reported alongside. Most published anomalies earn close to nothing
after bid-ask costs (Chen & Velikov 2023), so screening gross returns spends
the later stages on candidates that were never tradable. The cost model is an
estimated effective spread from CRSP times turnover, fixed before scoring.

**Stage 3 comparison set.**

- *Known factors (V-21):* the **daily** Fama–French five factors plus
  momentum from Ken French's library, the same frequency as the candidate
  returns. `capstone.data.load_ff5_momentum()` inner-joins the daily FF5 (2x3)
  and Momentum files on date, so it covers only days present in both (FF5
  starts 1963-07-01). Values are decimal returns; the library's `-99.99` /
  `-999` missing-value codes become `NaN`.
- *RF is returned, not regressed on.* The loader's columns are `Mkt-RF`,
  `SMB`, `HML`, `RMW`, `CMA`, `RF`, `Mom`; the regressors are
  `capstone.data.FF5_MOMENTUM_REGRESSORS`, the same list without `RF`. `RF`
  is there to turn a raw return into an excess return: dollar-neutral
  long-short candidates (the `backtest` default, `demean=True`) already are
  one, while a long-only series needs `RF` subtracted before the regression.
- *Why `capstone/data.py`, not `shared_data`:* Ken French data is public and
  freely redistributable, so it uses the public-data loader, which downloads
  and caches locally. `capstone.shared_data` is reserved for the licensed
  CRSP/Compustat pull (`docs/shared_data.md`).
- *Known signals:* the Chen & Zimmermann open-source anomaly portfolios (over
  200 published signals), plus any signal we already hold. An agent that has
  read the literature tends to rediscover published anomalies, and those earn
  about half as much after publication (McLean & Pontiff 2016). Adding value
  beyond this set is the test of novelty.

Stage 3 runs at daily frequency against the factors above. α₃ = 0.05 is
registered for it (2026-11-28; [`validation/framework.md`](validation/framework.md),
"Registered thresholds: frozen for every run"), not yet in force: the run
driver still registers no stage 3. The Chen & Zimmermann
portfolios are monthly and
will be considered later, as a separate decision. The alpha regression itself
(estimator, standard errors) belongs to `spanning`
([`validation/incremental-value.md`](validation/incremental-value.md)).

**Calibration range for the share of real candidates.** Start at 0 to 5% for
agent-generated candidates. Harvey & Liu (2020) use up to 20% for a curated
database of strategies already known to have worked, which is not our setting.
Update the range as planted signals and the ledger's history give base rates.

**Data.** Index membership as of each date, not today's members, and returns
that include delisting returns (Shumway 1997). Either mistake biases every
backtest upward, and no method in this document can correct it.

## What exists

| Module | Methods | Status |
|---|---|---|
| `synth`, `backtest` | `make_return_matrix`, `candidate_returns` | done |
| `evaluate` | `sharpe_variance` / `sharpe_test` (normal, non-normal, autocorrelation-robust), PSR, MinTRL, implied independent trials | done |
| `evaluate` | `holm`, `benjamini_yekutieli`, `estimate_pi0`, `storey_qvalues`; adjusted p-values and `evidence_profile`; one-sided `pvalue_greater` | done |
| `evaluate` | `empirical_null`, `local_fdr` and `evidence_profile`'s `lfdr` column (Efron): empirical-null estimates and per-candidate null probabilities that allow for correlation | done |
| `bootstrap` | stationary bootstrap, block-length selection | planned |
| `snooping` | White's Reality Check, Romano–Wolf step-down | planned |
| `cv` | purged k-fold with embargo (from the Alpha-GPT work), walk-forward | planned |
| `pbo` | CSCV / probability of backtest overfitting | done |
| `spanning` | incremental value over known factors (`factor_alpha`: FF5 + momentum, HAC); over accepted signals (QUANTIT-50) planned | factor alpha done |
| `evaluate` | `haircut_sharpe`: Harvey–Liu haircut (their reference code), ledger trial count | done |
| `search_fdr` | search-adjusted p-value for a hypothesis's best of K variants: block bootstrap of the family maximum (`bootstrap_family_pvalues`, from Carl's branch), or exact for independent or equicorrelated variants (`rho=`); search-adjusted FDR (López de Prado & Fabozzi 2026); max-of-mixture fit over assumed K, a sensitivity table, not a gate | done |
| `grading` | the gate's graded scores (BY, Holm, local FDR, PSR, MinTRL, haircut Sharpe with the ledger trial count), batch diagnostics and the expected mean: reported, never read back into a decision | done |
| `gate` | staged, pre-registered scorecard; trial count from the ledger; holdout looked at once, with a named authorizer; stage 3 measured when a factor frame is registered | done |

Already in `evaluate`: `benjamini_hochberg`, `bonferroni`,
`deflated_sharpe_ratio`, `expected_max_sharpe`, and `false_discovery_rate` /
`power` for scoring a selection rule against known truth.

## Reading the haircut Sharpe

Notes from QUANTIT-51 and QUANTIT-52 (Pin-Hua).

**The haircut Sharpe is a graded score, not a gate** (stage 4 in
`validation/framework.md`; the gate there is BH across the survivors). The trial
count comes from `runlog.trial_count()`, and an empty ledger raises rather than
quietly applying no haircut. Estimate the returns' lag-1 autocorrelation and
pass it as `autocorrelation`: the default assumes none, which on autocorrelated
returns lets a no-skill winner through far above the level.

`haircut_sharpe` follows **Harvey & Liu's own reference code**
([`Haircut_SR.m`, `sample_random_multests.m`](https://people.duke.edu/~charvey/backtesting/)),
not a reading of the paper, because the two differ in ways that change the
number. `scripts/haircut_reference.py` is a literal transcription of those two
files and is the oracle the tests compare against.

What the authors do, and what it costs us:

- **Two-sided p-values on a t distribution** with N−1 degrees of freedom for the
  reported Sharpe, and on a *normal* for the simulated trials. There is no
  one-sided option, so the haircut is the one place in this module that does not
  screen on `pvalue_greater`.
- **Everything is converted to months, and a daily year is 360 days.** This
  contradicts the `periods_per_year=252` convention every other function here
  uses. It is confined to `haircut_sharpe`, documented there, and a test pins
  `sharpe_pvalue` at 252 so nobody "tidies up" the inconsistency in the wrong
  direction. Pass `n_obs` in the units named by `frequency`.
- **The unreported trials are simulated, not assumed away**, from the Harvey,
  Liu & Zhu (2014) empirical p-value distribution selected by
  `avg_correlation`. Holm and BHY are computed on each simulated family and the
  **median** over `n_simulations` repetitions is taken, so the result is
  stochastic — fix `seed` to reproduce it. Measured spread across 30 seeds: sd
  ≤ 0.0003 (Holm), ≤ 0.0045 (BHY) in Sharpe units.
- **The trial count is split, and the split is not cosmetic.** `n_trials` is the
  ledger's total, *including* the strategy being haircut. The authors' `num_test`
  (their `M`) is the number of **other** trials, so `num_test = n_trials - 1`.
  Their own code is inconsistent about which to use: **Bonferroni multiplies by
  `num_test`**, while **Holm and BHY use a family of `num_test + 1 = n_trials`**,
  and BHY's harmonic constant runs over that same `n_trials`. Both are
  reproduced as written; `.attrs` records `n_trials` and `num_test` separately so
  the convention in force is never in doubt.

Reference agreement (ours vs. the transcription, seed 0, 2,000 repetitions):
closed-form quantities — the monthly conversion, the p-value and everything
Bonferroni — agree to floating-point precision; Holm and BHY agree to within
0.006 in Sharpe units, against a test tolerance of 0.02.

One result worth keeping in mind: **BHY is *less* strict than Bonferroni here**,
which is the opposite of what the same two procedures do when the unreported
trials are assumed away instead of simulated. An earlier draft of this function
padded the family with NaN p-values, which put the reported strategy at rank 1
and made BHY the *strictest* of the three — out by 12 percentage points of
haircut on the same inputs. Simulating the family is what fixes it.
