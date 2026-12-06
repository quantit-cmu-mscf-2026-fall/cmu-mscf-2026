# Validation framework: one standard, calibrated to the generator

**Proposed 2026-10-04; team decisions recorded 2026-10-05 and 2026-10-06;
method for calibration settled 2026-10-21; thresholds frozen for every run,
with stage 3, registered 2026-11-28** (see "Registered thresholds" and
"Decisions" at the end; three items still open). This page says how
the methods in [`../validation.md`](../validation.md) and the workstream briefs
fit together into one decision. It adds no method of its own.

## The problem this solves

Each method we have, or have planned, answers a real question. Applied
together as a checklist, though, they reject almost everything, including real
signals of the strength an agent can plausibly find. That is not a bug in any
one method. A candidate that must pass every gate faces a rule that is never
more powerful than its strictest gate, and usually much less, because each
gate spends part of the same evidence. Several of our methods also apply the same
penalty: Holm, BY, the deflated Sharpe, the haircut Sharpe and the Reality
Check all correct for how many candidates were tried, so applying three of them
charges that penalty three times.

So the framework does two things:

1. **Each method gets exactly one role**, and each stage has exactly one gate.
2. **Gate thresholds are calibrated** to how good our generator actually is
   (its base rate of real candidates, their strength and how correlated its
   output is), measured on simulated candidate sets with known truth. They are not left at
   textbook defaults.

## Four roles

| Role | What it does to a candidate | Costs power? |
|---|---|---|
| **Construction requirement** | How every candidate's performance series is *built*. Not a test: a series built any other way isn't admissible. | No |
| **Gate** | Pass or fail at a threshold fixed before scoring. Exactly one per stage. | Yes, and this is the only role that does |
| **Graded score** | Reported next to the gate on the scorecard, never used to reject. Lets a reader see *how* strong the evidence is. | No |
| **Batch diagnostic** | Judges the search that produced a set of candidates, not any one candidate. It tells us how strict the gates need to be. | No, not directly |

The point of separating them is that only gates remove candidates. Everything
else either guarantees the series is honest (construction) or informs a person
(scores, diagnostics), without stacking another rejection rule on top.

## One correction for luck per stage

These all answer the same question: *is this better than the best of what
searching through that many no-skill candidates would produce?*

- Bonferroni, Holm, Romano–Wolf: chance of *any* false call
- BH, BY, Storey q, local FDR: share of false calls among those made
- Deflated Sharpe, haircut Sharpe, Reality Check, SPA: the best result
  compared with the best of many null candidates

**Each stage uses one of them as its gate.** The others may appear as graded
scores. Using two as gates at one stage charges for the same search twice.

## The catalog

Known weaknesses are measured ones, from the PRs cited.

| Method | Failure mode it catches | Unit | Strength | Known weakness | Role | Stage |
|---|---|---|---|---|---|---|
| Purged k-fold with embargo (`cv`, #34) | Look-ahead through overlapping labels | candidate | Removes leakage when a model is fitted | Not needed for a series with no fitted parameters | Construction | all |
| Walk-forward (`cv`, planned) | Using the future to refit | candidate | Mimics live refitting | Fewer test dates than k-fold | Construction | all |
| Net-of-cost returns (#43) | Untradable signals | candidate | Most anomalies vanish after costs | Cost model is an estimate | Construction | all |
| Point-in-time data, delisting returns (#43) | Survivorship and look-ahead in data | data | No method below can fix this | Needs the right data source | Construction | all |
| Holdout 2021–2025, looked at once (#43) | Reusing the final test; search overfitting of any kind | data | Independent of the search, so it guards the end-to-end FDR however hard the agents searched | The pipeline's real bottleneck: in the method's test runs (q₄ = 0.50) about 11% of real Sharpe-1.0 survivors and 40% of Sharpe-0.5 survivors failed it. Predates the agents' model cutoff, so a pass is not established against memorisation | Construction | 4 |
| HAC Sharpe test, one-sided (`sharpe_test`, #29) | One series being luck | candidate | Allows for autocorrelation and fat tails | Slightly liberal in small samples (5.5–8% at a nominal 5% on AR(1) nulls), more so in the far tail under fat tails and GARCH | Input to the stage-4 gate (holdout p-values); graded score at stage 1 | 1, 4 |
| BH adjusted p (`bh_adjusted`, #31) | Luck across many candidates | candidate | Most power of the FDR controls | Guarantee needs positive dependence, i.e. one-sided tests | **Gate** | 1 |
| BY adjusted p (`by_adjusted`, #31) | Same | candidate | Valid under any dependence | Costs power; never failed in our simulations where BH held | Graded score | 1 |
| Holm adjusted p (`holm_adjusted`, #31) | Any false call | candidate | Strictest guarantee | Far too strict for a screen | Graded score | 1, 4 |
| Storey q (#31) | Same as BH | candidate | More power when candidates are independent | **Unsafe when correlated**: 10–14% any-discovery rate at a nominal 5% | Graded score, independent candidates only | — |
| Local FDR / empirical null (`local_fdr`, #54) | Same as BH, under correlation | candidate | A probability of being null per candidate, against a null that moves with a shared factor | Needs 200+ p-values; "real" means stands out from the other candidates, not Sharpe above zero | Graded score (`lfdr` column); replaces the stage-1 gate only if the harness shows a power gain | 1 |
| Family-level bootstrap max + BH (`bootstrap_family_pvalues`, #67, adapted from Carl's `carl/validation1-hypothesis-fdr`) | Search within one hypothesis | hypothesis | Keeps any correlation pattern between a hypothesis's variants; each family's null rate 0.047–0.060 at a nominal 0.05 | Needs the family structure recorded and at least 10 blocks of data per variant; 1.3–1.7× liberal at the 1% level with fat tails over 4 years (finite-sample) | **Gate** (stage 1) and the baseline's input | 1 |
| Search-adjusted family p-value (`search_adjusted_pvalue`, #51) | Search within one hypothesis | hypothesis | Exact for independent or evenly correlated variants (`rho=`); no resampling | The independent formula over-corrects near-copies (power 0.64 vs 0.81 at K = 20, ρ = 0.9); built on HAC p-values, too optimistic in the tail under fat tails and GARCH | Fast cross-check on the bootstrap | 1 |
| PSR, MinTRL (#29) | Too short a track record | candidate | Readable: "how many years would we need?" | Single-candidate; no multiple testing | Graded score | 2, 4 |
| Robustness to lags, costs, sub-periods | Fragile signals | candidate | Catches results that hang on one choice | Each check is another test if used as a gate | Graded score | 2 |
| PBO / CSCV (`pbo`, #35) | Overfitting in the *selection* of the best | batch | Measures the search, not one candidate | 0.5 is the no-skill baseline; a single set ranges 0.08–0.89 (100 no-skill sets, 1000 × 50, `n_blocks=10`) | Batch diagnostic | 2 |
| Average correlation, implied independent trials (#29) | Overcounting correlated trials | batch | Explains why a correction is strict | Must not replace the ledger count in a decision | Batch diagnostic | all |
| Search-adjusted FDR estimate (below) | Hidden specification search | batch | Uses what we can see: the whole search | Depends on the search being fully logged | Batch diagnostic | 1 |
| Spanning alpha (`spanning.factor_alpha`, #362) | Known factor in disguise; copy of a held signal | candidate | The novelty test | Against FF5 + momentum only; spanning over signals already held (QUANTIT-50) is not built. Connected to `run_gate` only when a config registers a factor frame | **Gate** | 3 |
| Deflated Sharpe (#29) | Best of N trials being luck | candidate | Uses the ledger count and the spread of trial Sharpes | Answers "is the best of N real?", not "is each survivor real?". As the stage-4 gate it lost to BH across survivors in every calibration run, and charging the searched count cut power to 0.08 | Graded score | 4 |
| Haircut Sharpe (`haircut_sharpe`, #65) | Same | candidate | Readable as "the Sharpe after the search"; follows the authors' code | Same question as the deflated Sharpe | Graded score | 4 |
| Reality Check, Romano–Wolf, SPA (planned) | Best of many correlated candidates | set | Keeps correlation by resampling | Not built yet; same question as the deflated Sharpe | Alternative stage-4 gate | 4 |

## The funnel, with roles assigned

The stages are the ones in [`../validation.md`](../validation.md). Stages 1–3
work on the search period and stage 4 on a holdout that nothing before it has
seen; that untouched holdout is what makes a loose screen safe.

| Stage | Data | Gate | Graded scores reported | Batch diagnostics |
|---|---|---|---|---|
| 1. Screen | Search period, 1990–2020 (#43) | BH ≤ q₁ across hypothesis families, on each family's search-adjusted p-value (bootstrap max) | BY, Holm, `lfdr`, raw p | Search-adjusted FDR, average correlation |
| 2. Robustness | Search period | — (no gate; see "Stage 2" below) | PSR, lag / cost / sub-period sensitivity | PBO of the search |
| 3. Incremental value | Search period; daily FF5 + Momentum (#75); monthly anomaly portfolios deferred | Spanning alpha p ≤ α₃ | Factor loadings | — |
| 4. Final decision | Holdout, 2021–2025, looked at once | BH ≤ q₄ across the survivors' one-sided holdout p-values | Deflated Sharpe, haircut Sharpe, Holm, MinTRL | — |
| 5. Incubation | Live or paper | — | Realised vs. expected Sharpe | — |

The search is paid for once, at stage 1, where each family's p-value is
adjusted for everything it tried and BH runs across families. Stage 4 charges
only for the candidates taken to the holdout: it is independent data, so the
search no longer competes there (López de Prado & Fabozzi 2026 make the same
point about independent validation data). Charging the full searched count
again at stage 4 is the double penalty this page warns against; in calibration
it cut power from about 0.47 to 0.08 (#68). Stage 4's level can be loose
because the stages multiply: in the method's test runs stage 1 removed over 99% of null families (99.4% in the confirmation run),
and the target is the end-to-end FDR.

### Stage 2

#43 gives agents and stages 1–3 the whole search period, 1990–2020, so stage 2
has no unseen dates to confirm on. Calibration compared splitting off the
last seven years for a stage-2 confirmation against giving stage 1 all 31
years and letting the holdout confirm. Not splitting found more real signals
in all three runs (mean power 0.54 vs 0.47, 0.66 vs 0.59 and 0.69 vs 0.63) at
the same FDR target. The holdout already guards the end-to-end FDR, however hard the agents
searched, and splitting costs stage 1 seven years.

So stage 2 is not a gate. It reports graded robustness checks on the search
period (sensitivity to costs, lags and sub-periods; PSR; the search's PBO) for
a reader to weigh, and nothing is rejected there. Walk-forward (QUANTIT-45)
belongs here too, for candidates with fitted parameters.

## Search-adjusted testing

López de Prado & Fabozzi (2026, SSRN 6450418; issue #41) argue that the
false-discovery rate **cannot be identified** from reported statistics when
those statistics are the winners of a search over many specifications. Very
different mixes of real candidates, effect sizes and search intensity produce
nearly the same profile of reported significance and imply very different FDRs.
In their illustration (Section 4.4), a world where each report is the best of
10 variants and 95% of variants are null, and a world with no search and 15%
nulls, report almost the same upper tail; their FDRs are 0.575 and 0.083.
Fitting their best-of-K model to 212 published predictors gives an FDR of 0.83
at the best-fitting K = 5, which the authors stress is conditional on the
assumed search model, not a measurement of it.

Our position differs from the published literature in one useful way: **we can
see the whole search.** The ledger records every trial, and the factor store
(#46–#49) records every proposal with its lineage. So:

- **The stage-1 unit is the hypothesis family**: one economic idea and all the
  expressions and parameters tried for it. Its p-value is adjusted for its own
  search, by a bootstrap of the family maximum (`bootstrap_family_pvalues`,
  #67, adapted from Carl's branch; decided, Q2). `search_adjusted_pvalue`
  (#51) with the family's measured correlation `rho` is a fast cross-check,
  not the gate: under fat tails and GARCH its HAC inputs are too optimistic in
  the tail (see "What the method's test runs showed"). BH then runs across families. This *replaces* BH
  across every individual variant; it is not added on top. Every evaluated
  variant needs a family: the gate raises on one without.
- **Use the real K.** An "effective" count such as
  `implied_independent_trials` makes the adjustment anti-conservative (#51
  review); allow for correlation through `rho` or the bootstrap instead.
- **The deflated Sharpe's trial count is everything searched**, not only what
  was reported.
- **Methods that estimate the share of nulls from the candidates' own
  statistics** (local FDR, empirical Bayes, Storey's π₀) have the same problem
  if they are fed only winners; the paper's Theorem 1 names them. Feed them
  every trial, or the family-adjusted p-values.
- **The search-adjusted FDR estimate is a batch diagnostic,** and a
  sensitivity table rather than a gate: on pure noise it can read "mostly
  real" (#51). A high estimate for a batch says the generator is searching
  hard for little, and stage 1 should be tightened for that generator, not
  loosened.
- **The search has to be recorded** (decided, Q4). The factor store is the
  source of truth for lineage: its proposals table records `hypothesis_id`
  and `parent_factor_id` for every proposal, rejected ones included (#47).
  Since #77 the unit of trial is a *variant* (a factor under one trading
  spec). #78 logs each evaluated variant to the ledger with `factor_id` and
  `variant_id`, and its family resolves through the store (`hypothesis_of`).
  **K for a family is its evaluated variants**: one ledger variant entry
  each, and the columns the stage-1 gate receives for that family.
  Results already go back to the agent: the deepen move scores each edit on
  its search-period p-value (#79). So the search adapts to search-period
  scores, which is what the sealed holdout guards against. Whether a result
  was shown to the agent is not yet recorded per trial. Without this record,
  K is unknown and the identification problem comes back.

## Calibration

This page fixes the **method**; the threshold **values** q₁, α₃ and q₄ come
from running that method on structures measured from our real generator, and
are written here, with the date and the parameter file, before any real
candidate is scored. They are registered once, for every run whose structure
lies in the envelope they were calibrated on ("Registered thresholds: frozen
for every run" below); the first registration, for crsp-v1 alone, is kept
below it as the record.

**What "calibrated on real data" means.** The thresholds are tuned on
*simulated* candidate sets whose structure is measured from the real
generator's output, never on which real candidates pass. Picking a cut-off
by looking at real candidates' results is multiple testing of its own, and
the holdout is never used for it. What we measure from the generator is
structure only, none of which reveals whether a strategy works:

- search intensity K per hypothesis (evaluated variants per family, from the
  ledger, #78);
- correlation within a family and across families
  (`evaluate.average_correlation` on the search-period returns);
- lag-1 autocorrelation, tails and volatility clustering of the variants'
  returns;
- the periods: 31 years of search and a 5-year holdout (#43).

What we cannot measure is how many ideas are real or how strong they are, so
those are a grid: a share of real ideas π₁ from 0 to 5%
([`../validation.md`](../validation.md), "Decisions the stages depend on")
and an annual Sharpe of 0.5 to 1.5 net of costs.

**Target (decided, Q5):** one flat **end-to-end false-discovery rate of 10%**
among candidates that pass the final stage. Incubation is a further check, not
part of the target. **A false discovery is an accepted family with no alpha
against daily FF5 + Momentum** (decided 2026-11-28), whatever its mean return:
a family that earns factor premia alone is not a discovery, and the
calibration counts it against the rule. No separate miss-to-false-discovery ratio: fixing the FDR
already implies it.

**The procedure** (`scripts/calibrate_validation.py`, #68):

1. Simulate candidate sets with the measured structure, planting real ideas
   at each share and strength in the grid, with known truth.
2. Run the whole pipeline on each set, not each method alone, with the
   stage-1 gate as it will run on real data: the bootstrap of the family
   maximum (#67; `"stage1": "bootstrap"`, as in
   `calibrate_validation_confirm_bootstrap.json`).
3. For each candidate threshold set, measure the end-to-end FDR and power in
   every setting, and how bad the bad runs get (the chance of any false
   discovery, the 90th-percentile and worst count per run).
4. Choose the set with the most mean power whose **worst-setting** FDR is at
   most 10%, with margin, because false discoveries cluster (below). A set
   that only just meets the target in simulation is not safe to register.
5. Register it here, before scoring, for an **envelope** of structures, not
   one run: the worst case is taken over every world of the envelope, so the
   thresholds are frozen for every run inside it. A new agent, model, prompt
   set or search budget changes K and the correlations; a run's measured
   structure is checked against the envelope, and only a run outside it goes
   back to a person, who widens the envelope, reruns this procedure and
   registers again here before that run is scored. Thresholds are never
   re-chosen per run (an autonomous pipeline would otherwise pick its own
   thresholds again with every search).

Stage 3 is simulated by `capstone.stage3_power` (worlds with the measured
factor exposure; `scripts/calibrate_stage3.py`), and `run_gate` measures it
when the config registers a factor frame
(`factors_digest`) and `thresholds.alpha3`: each stage-2 survivor's chosen
variant (search period) is tested with `spanning.factor_alpha` as an excess
return (the gate's matrix is dollar-neutral long-short, so no `RF` is
subtracted), the one-sided alpha p-values are BH-adjusted across the families
tested, and a family passes at adjusted p <= α₃. Each p is first adjusted for
the family's k variants (`search_adjusted_pvalue`, with the variants' residual
correlation as rho). That is not stage 1's correction repeated: stage 1 tests
mean return, stage 3 the chosen variant's alpha, and variants of one idea share
their factor exposure, so choosing the best Sharpe also chooses a high alpha
estimate and the raw p over-rejects (about 31% at a nominal 10% in null
families). A config that registers neither passes stage 2's survivors through, as
before (`s3_measured` False).

**The funnel decides (Q5, 2026-11-28).** Until stage 3 was simulated, the
decision rule was the baseline, **BH on each family's bootstrap p-value**
(#67), registered at 5% for crsp-v1, because the funnel without stage 3 did
not beat it. Counting a factor-premia family as false, the baseline's worst
FDR is 0.83 and the funnel with stage 3 measured is safe and the more
powerful of the safe rules, so it replaces the baseline. The baseline is still
computed and reported alongside.

**The null check still applies:** on sets with no real candidates, the
calibrated funnel must pass almost nothing (`CLAUDE.md`, "Research hygiene").

### Registered thresholds: frozen for every run (2026-11-28)

**Why frozen.** The pipeline is meant to run on its own, judging new factors
from new papers search after search. Recalibrating for each search would choose
thresholds again every time, and no one could supervise that. So the
thresholds are calibrated once, over an envelope of structures wider than any
one run, and every run inside the envelope is judged with them unchanged.
Within it the tests adapt by construction: BH to the number of families,
`search_adjusted_pvalue` to each family's k and residual correlation, the
bootstrap to the run's own dependence.

**The envelope** (`scripts/calibrate_stage3_envelope.json`; worlds from
`capstone.stage3_power`; factor returns a block bootstrap of the real daily
FF5 + Momentum, 1990–2020, except where noted). Structures are measured with
`scripts/measure_factor_structure.py` (ledger `generator-factor-structure`):
loadings, R², residual dependence; no intercept, mean or p-value is read.
Residual tails are matched with `scripts/match_tails.py`
(`match_tails_stage3.json`, ledger `generator-tail-match`). Every run read
the same cached factor history, 7,811 days from 1990-01-03 to 2020-12-31,
`factors_frame_digest` `d766f8fa98594797…` (computed afterwards from that
cache, written 2026-11-26 before the first run; later runs log it).

| Cell | Families (variants) | Factor R², median | Residual within / across corr. | AR(1) | Tails (t, GARCH) |
|---|---|---|---|---|---|
| crsp-v1 | 15 (12–300) | 0.53 | 0.45 / 0.042 | 0.06 | t₆, (0.22, 0.72): kurtosis 7.0 vs 6.6 measured |
| crsp-v1, normal factors | as crsp-v1, factors drawn from a normal | 0.53 | 0.45 / 0.042 | 0.06 | as crsp-v1 |
| crsp-v1 stress | as crsp-v1, loadings × 1.5 | about 0.72 | 0.80 / 0.042 | 0.15 | as crsp-v1 |
| crsp-v3-50p | 92 (6–138) | 0.30 | 0.54 / 0.041 | 0.06 | t₄.₅, (0.22, 0.70): kurtosis 10.2 vs 9.2 measured |
| crsp-v3-50p stress | as crsp-v3-50p, loadings × 1.5 | about 0.49 | 0.80 / 0.041 | 0.15 | as crsp-v3-50p |

crsp-v1 is the run re-scored after #377 (code 314d82f, data `0f09ec35146e`).
crsp-v3-50p is the Drive run of 2026-11-15, scored **before #377** (data
`6c1295f853f3`); it is re-measured once re-scored, and the thresholds stand if
it stays inside the envelope. Real families are planted at 0, 1, 2 or 5 per
world, with an information ratio on the residual of 0.5, 1.0 or 1.5; 31 years
of search, a 5-year holdout, 1,999 bootstrap draws.

**Procedure.** 150 selection seeds per cell (0–149) over q₁ ∈ {0.05, 0.1,
0.2, 0.3}, α₃ ∈ {none, 0.02, 0.05, 0.1, 0.15, 0.2}, q₄ ∈ {0.3, 0.5, 0.7},
with the baseline and the baseline followed by stage 3 on the same worlds.
The rule was fixed after the selection results and before any confirmation
result was read (three crsp-v1 confirmation cells had finished, unread): the
registered set is the first rule, in order of selection power among the rules
safe on the selection seeds, whose worst FDR over every cell and setting is
also at most 0.08 on 150 fresh seeds per cell (1000–1149,
`calibrate_stage3_envelope_confirm.json`). That rule picked q₁ 0.30, q₄ 0.70.
**On review (2026-12-02) the next set in the same order, q₁ 0.20, q₄ 0.50,
was registered instead**, after the confirmation results were known: at
q₄ = 0.70 a lone survivor passes stage 4 with a holdout p up to 0.70 (a
5-year holdout Sharpe down to about −0.23; 70% of zero-alpha survivors pass),
so the holdout would hardly reject anything, and its protection against what
the simulation leaves out is the reason it is kept. At q₄ = 0.50 a lone
survivor needs a positive holdout mean. The switch is stricter at both
stages and passed the same confirmation.

**The search behind it, all on the ledger** (tag `stage3` unless noted):
- one provisional sweep on crsp-v1 alone, read before the envelope was set
  (2026-11-27 UTC; 200 seeds; q₁ ∈ {0.05, 0.1, 0.2}, q₄ ∈ {0.3, 0.5},
  α₃ ∈ {0.05, 0.1, 0.2, 0.3}; tails not yet matched). Its best rules sat on
  that grid's loose edge, and the envelope's grid was widened after it, to
  q₁ = 0.3, q₄ = 0.7 and α₃ = 0.02, where the registered q₁ and q₄ lie;
- eleven envelope runs (`generator-calibration`): five selection cells, five
  confirmation cells and one start the machine stopped before it wrote any
  result;
- two tail matches (`generator-tail-match`) and two structure measurements
  (`generator-factor-structure`, tags `methodology` and `calibration`: crsp-v1
  rescored and crsp-v3-50p).

**Registered:**

| | Value |
|---|---|
| Decision rule (Q5) | **The funnel**; the baseline is reported alongside |
| Stage 1 | BH at **q₁ = 0.20** on the bootstrap family p-values (`stage1 = "bootstrap"`; at least 1,999 draws, and n_boot + 1 ≥ families / q₁) |
| Stage 2 | No gate (as before) |
| Stage 3 | **α₃ = 0.05**: the chosen variant's spanning alpha against daily FF5 + Momentum on the search period, adjusted for the family's k variants, BH across stage 2's survivors |
| Stage 4 | BH at **q₄ = 0.50** across the stage-3 survivors' one-sided holdout p-values; coverage guard 0.5, as before |
| Envelope | The range of 9 simulated cells (the 5 above and 4 verification cells below), each measured as a real run is at registration (`capstone.structure.factor_structure`, 5 worlds per cell, `scripts/envelope_bounds.py`), rounded outward: 15–92 families of 6–300 variants; residual correlation 0.336–0.788 within a family (pooled over pairs), at most 0.049 across; medians across variants of the residuals' AR(1) at most 0.151, excess kurtosis at most 18.8 and squared-return AR(1) at most 0.271; median factor R² 0.228–0.676; median idle share 0 (idle days were not simulated here; #361 calibrated them for crsp-v1). crsp-v1, crsp-v3-50p and its pre-#377 scoring all lie inside. A run outside any of these is not scored with these thresholds |
| File | `scripts/gate_frozen.json` (`capstone.envelope.load_frozen`) |

**How a run is held to it.** `config/e2e_crsp.toml` states this set and names
the file (`[gate] envelope`). At registration (`pipeline.manifest.register_search`)
a real-data run is refused unless its thresholds equal the file's and its
structure, measured on the search matrix against the run's FF5 + Momentum frame
(`pipeline.stage3.factor_frame`), lies inside the envelope
(`envelope.OutsideEnvelope` names each bound it breaks); nothing is registered
then. Inside, the gate config registers α₃ and the frame's digest, and the
manifest records the check and the file's digest. The gate run must be handed
the same frame. `scripts/gate_crsp_v1.json` stays as crsp-v1's first
registration; crsp-v1 is scored under this set by registering it again.

**Results on the confirmation seeds** (worst FDR over all cells and settings /
mean power over cells):

| Rule | Worst FDR | Power | False families accepted per null world |
|---|---|---|---|
| **Funnel, q₁ 0.20, α₃ 0.05, q₄ 0.50 (registered)** | **0.060** | **0.774** | 0.01–0.08 |
| Funnel, q₁ 0.30, α₃ 0.05, q₄ 0.70 (first by the selection rule; not registered, above) | 0.069 | 0.789 | 0.01–0.09 |
| Baseline + stage 3, q 0.10, α₃ 0.02 (best rule without a holdout) | 0.051 | 0.768 | 0.01–0.05 |
| Funnel, q₁ 0.10, α₃ 0.10, q₄ 0.50 (not safe) | 0.088 | 0.798 | 0.03–0.12 |
| Funnel, q₁ 0.10, q₄ 0.50, stage 3 passed through | 0.81 | 0.83 | 3.2–22 |
| Baseline, BH at 0.05 (crsp-v1's registration) | 0.83 | 0.90 | 3.5–26 |

On the selection seeds the registered set had 0.073 / 0.765; pooled over all
300 seeds, 0.067 / 0.769. Its worst setting is crsp-v3-50p's null world
(0.060); per cell on the confirmation seeds its worst FDR is 0.027 (crsp-v1),
0.017 (normal factors), 0.040 (crsp-v1 stress), 0.060 (crsp-v3-50p) and 0.040
(crsp-v3-50p stress), and its power 0.83, 0.84, 0.74, 0.78 and 0.69. By
strength, it finds 38% of real families at an information ratio of 0.5, 95%
at 1.0 and 99% at 1.5.

**What it shows.**
- Factor premia pass stage 1. Without stage 3 every rule accepts several
  zero-alpha families per null world; the baseline at 5% accepts 3.5 in
  crsp-v1 and 16.5 in crsp-v3-50p.
- Stage 3 rejects more than its level on stage 1's survivors: at α₃ = 0.10
  the funnel's worst FDR is 0.088, and BH at α₃ alone would promise 0.10
  with every family null. The likeliest reason is that stage 1 selects
  families whose residual returns happened to be high, which tilts their
  alpha p-values; it is why α₃ is small. Testing stage 3 across all families
  instead of stage 1's survivors is untested.
- At the same standard the funnel finds about as many real families as the
  best rule without a holdout (0.774 vs 0.768) and keeps the holdout, whose
  protection against what the simulation leaves out (look-ahead, regime
  change, search the ledger missed) the simulation can't value.
- Drawing factors from a normal instead of the real history changes little
  (0.017 vs 0.027 for the registered set in crsp-v1).

**Verification (2026-12-03; `calibrate_stage3_verify.json`, fresh seeds from
2000).** The registered set on three more cells, from Cal's review: the
binding cell re-run on crsp-v3-50p's re-scored structure with 300 seeds, one
cell past each of the envelope's two lower bounds as first written, and one
with more correlation across families: the GARCH variance lowers measured
correlation, so the cells measured 0.033 across families against the runs'
0.042.

| Cell | Worst FDR (95% interval) | Power | Baseline at 5% |
|---|---|---|---|
| crsp-v3-50p re-scored (300 seeds) | 0.037 (±0.021) | 0.76 | 0.66 |
| crsp-v1, residual correlation 0.35 (150 seeds) | 0.023 (±0.024) | 0.83 | 0.67 |
| crsp-v3-50p re-scored, loadings × 0.65 (300 seeds) | **0.074** (±0.030) | 0.81 | 0.47 |
| crsp-v3-50p re-scored, across-family correlation 0.06 (150 seeds) | 0.030 (±0.027) | 0.75 | 0.70 |

The low-loading cell is now the binding one: with less factor exposure,
stage 1 picks families more on residual luck, which tilts their stage-3
alpha p-values. It passed narrowly on its first 150 seeds (0.077), so 150
more were run (the cell's second entry) and the two are read together; at
300 seeds it meets the 0.08 limit, but its interval reaches 0.10. The ledger
holds these five runs (`generator-calibration`, tag `stage3`) and the
re-measured crsp-v3-50p (`generator-factor-structure`).

**Limits.** A null family here has exactly zero alpha; a real
family's alpha net of costs is likely below zero, so the simulated false
rate is if anything high. Loadings within a family vary independently by
factor and variant. Every family's loadings are rescaled by the run's median
residual volatility, so a simulated world's factor share is not the run's:
the simulated R² median is about 0.40 in the crsp-v1 cells (0.53 measured)
and 0.39 in the crsp-v3-50p cells (0.30 measured). The envelope is
therefore measured on the simulated worlds, not on the runs.

### Registered thresholds: crsp-v1 (2026-11-16)

Superseded for scoring by the frozen set above (crsp-v1 lies in its envelope);
kept as the record of the first registration.

**Generator:** `factor-trees/claude-opus-5/v7/agent-deepen`, run `crsp-v1`,
data version `6c1295f853f3`, discovery period 1990-01-03 to 2020-12-31. The
holdout was not opened.

**Measured structure** (`scripts/measure_generator.py`, ledger
`generator-structure`; returns and family labels only, no mean, Sharpe or
p-value read):
- 15 hypothesis families, 594 variants, from 12 to 300 per family;
- mean correlation within a family 0.59 (0.90 between one factor's trading
  specs), across families 0.02. The pooled 0.59 mostly reflects the
  300-variant family (94% of the within-family pairs, 0.59 on its own); the
  families' own means run from 0.21 to 0.95, median 0.84;
- lag-1 autocorrelation 0.12; excess kurtosis 12; autocorrelation of squared
  returns 0.27.

**K, the variants each family searched.** The matrix holds 99 factors × 6
trading specs = 594 variants: the 53 factors drawn from papers and 46 the
deepen agent added, all to one family (the 300-variant one, whose 4 seed
factors it refined). The run's ledger counts 693 trials and its summary
reports 73 deepened children judged, so up to 27 children were evaluated but
are not in the matrix. If they were scored on the search period they are
trials of that family, and the calibration below is rerun with that family at
K = 462 (27 × 6 more; the last column of the table below).

These are in `scripts/calibrate_crsp_v1.json`. Tails and volatility
clustering were matched by simulating with t₅ innovations and GARCH
(0.25, 0.70), which gives kurtosis 14 and squared-return autocorrelation
0.28 under the same measurement. With 15 families, the share of real ideas
is a count: 0, 1 or 2 real families, at an annual Sharpe of 0.5, 1.0 or 1.5.

**Registered** (`scripts/calibrate_generator.py`, 400 seeds, ledger
`generator-calibration`, tags `synthetic` and `calibration`):

| | Value |
|---|---|
| Decision rule (Q5) | **Baseline: BH at q = 0.05** on the bootstrap family p-values |
| Funnel, reported alongside | stage 1 BH at **q₁ = 0.10** on bootstrap family p-values; stage 2 no gate; stage 4 BH across survivors at **q₄ = 0.50** |
| Stage 1's p-value | `stage1 = "bootstrap"`, 1,999 draws |
| α₃ | not registered: the config has no `factors_digest`, so the gate passes stage 3 through (an unsimulated α₃ is not registered) |
| Stage 4 coverage | a survivor needs a return on at least **half** of the holdout's business days (`min_holdout_coverage = 0.5`), or it fails stage 4 untested, staying in the family at p = 1 |
| Registered config | `scripts/gate_crsp_v1.json`: the `GateConfig` above, hash `5f590f13f63e94f33fbdf960089c1fc01881a6fedf2437d8afbc3a0c396af7da` (`8bda49ec…` before `decision_rule` was added to the hashed config; `5e89d78a…` before the coverage field) |

The decision rule is a hashed field of `GateConfig` (`decision_rule`): the
rule and its q (baseline, BH at 0.05) are in the config hash, so changing
either re-registers the gate; the gate run takes them from the config.

**One look at the holdout, whatever the config.** `run_gate` refuses a second
look under the same config hash (`HoldoutAlreadyOpened`), but any change to the
config is a new hash, so on its own it would allow a look per registration. The
look that no registration renews is `holdout_authority` (#231): one durable look
at the dataset, spent before any read, authorized by a named person, with
shared-data reads past 2020-12-31 refused while `CAPSTONE_HOLDOUT_GUARD` is on
(except a date-only calendar read). The two are connected (2026-11-30):
`run_gate` opens a holdout that reaches 2021 on non-synthetic data only under
an authorized protocol of the real dataset, and refuses before logging its
look a protocol that is unauthorized, for another config or period, or names
other candidates than the stage-3 survivors. The scoring step
(`pipeline.score`) runs in two parts with a person between them:
`prepare_holdout` computes the survivors without opening anything
(`gate.stage3_survivors`) and saves the protocol naming them, with the run's
envelope check as its calibration evidence; once a person authorizes it
(`holdout_authority.authorize`), `score` runs the gate, which opens the
holdout through `open_once` and writes the report. A protocol binds the
`capstone` code and the library versions it was prepared under: if either
changes before `score`, it can never be scored, and the dataset takes no
other protocol. So it is prepared only on the code that will score, with the
real-data provider merged, and nothing changes until the look. The provider
(`pipeline.holdout_returns.HoldoutReturns`) reads the shared daily file from
the search's start to the holdout's end once, under the look's access, builds
one panel over the span (`evaluation.holdout_panel`, refused without that
access) and trades each survivor's stored factor through the search's own code
(`evaluation.factor_outcome`); nothing is logged as a trial. A real protocol is
saved only after the provider is rehearsed on the search period and reproduces
the saved search matrix for the survivors; inside the look, the search-period
part is compared again and recorded (`holdout_reproduction.json`).

**Superseded hashes (2026-11-18).** `8bda49ec…` and `5e89d78a…` are superseded by `5f590f13…`.
The decision rule, q, stage thresholds and data are unchanged. `5e89d78a…` → `8bda49ec…` added the
stage-4 coverage guard (`min_holdout_coverage`), and `8bda49ec…` → `5f590f13…` moved `decision_rule` into
the hashed config. A ledger entry recorded under an older hash refers to this registration at that
step. It is not a different or tampered config.

`min_holdout_coverage = 0.5` is a guard against a survivor seen on a sliver of
the holdout, not a calibrated value: nothing was tuned to choose half. The run
registers the file's config with
`gate.register(GateConfig.from_dict(json.load(f)["gate_config"]))` on the
run's ledger before scoring, replacing the crsp-v1 manifest's earlier q₄ = 0.30
config.

Worst-setting FDR and mean power. The main run is followed by four
sensitivity runs: within-family correlation at the highest and lowest family's
level (0.90, 0.21), lighter tails with GARCH (0.20, 0.75), and the deepened
family at K = 462:

| Rule | Main | Corr. 0.90 | Corr. 0.21 | GARCH (0.20, 0.75) | K = 462 |
|---|---|---|---|---|---|
| Baseline, q = 0.05 | 0.042 / 0.865 | 0.060 / 0.828 | 0.036 / 0.930 | 0.043 / 0.862 | 0.047 / 0.862 |
| Funnel, q₁ = 0.10, q₄ = 0.50 | 0.047 / 0.850 | 0.058 / 0.814 | 0.050 / 0.896 | 0.049 / 0.845 | 0.049 / 0.836 |
| Baseline, q = 0.10 | 0.089 / 0.903 | **0.122** / 0.867 | 0.083 / 0.957 | 0.090 / 0.900 | **0.107** / 0.895 |
| Funnel, q₁ = 0.10, q₄ = 0.30 | 0.032 / 0.791 | 0.042 / 0.763 | 0.028 / 0.827 | 0.032 / 0.781 | 0.032 / 0.783 |

Both registered rules stay below 0.08 (the 10% target less a 2-point margin)
in every setting. With 400 seeds, an FDR near 0.05 has a standard error of
about 0.011, so the worst case (0.060) is 1.8 standard errors under the
cut. At K = 462 the registered rules' FDR moves by at most 0.005 and their
power by at most 0.014, so the 27 missing children, if they were scored,
don't change the registration. BH at 10% exceeds the target when variants are near-copies.
With 15 families a false discovery is usually the only discovery, so the FDR
here is close to the chance of any false discovery. The funnel does not beat
the baseline in simulation, so the baseline decides (Q5); the funnel is
reported beside it because its holdout guards against what the simulation
doesn't model.

**Idle days (2026-11-19, `scripts/calibrate_crsp_v1_idle.json`, 400 seeds).** The worlds
above trade every day, so stage 4's coverage guard never fired in them. Rerun with each
family idle (NaN returns) a share of days, in runs of 21 days on average, and the guard
applied as the gate applies it (`min_holdout_coverage = 0.5`):

| Idle share | 0 | 0.2 | 0.4 | 0.6 |
|---|---|---|---|---|
| Baseline, q = 0.05 | 0.042 / 0.865 | 0.050 / 0.816 | 0.036 / 0.765 | 0.059 / 0.682 |
| Funnel, q₁ = 0.10, q₄ = 0.50 | 0.047 / 0.850 | 0.058 / 0.803 | 0.038 / 0.687 | 0.000 / 0.025 |

Worst-setting FDR / mean power. Both rules stay under 0.08 at every share, so idle days
don't change the registration. The baseline loses power gradually, since fewer active days
carry less evidence. The funnel collapses once the idle share nears the guard: at 0.6 almost
every survivor has returns on fewer than half the holdout's days and fails stage 4 untested.
The 0 column reproduces the registered numbers above, so the guard changes nothing on
worlds without idle days. `measure_generator.py` now reports each variant's idle share and
idle-run length, counted from its first to its last return. If crsp-v1's idle share is
near 0.5, the funnel column reported beside the baseline says little, and the guard
should be set relative to each variant's own activity rather than to the calendar.

These thresholds belonged to this generator. Superseded (2026-11-28) by the
frozen set and its envelope: a new generator is checked against the envelope
(Calibration, step 5) instead of calibrated anew.

### What the method's test runs showed (2026-10-06, synthetic; #68)

Before any real generator exists, the procedure was run on a stand-in:
200 hypotheses × 10 near-copy variants (within-family correlation 0.9),
cross-candidate correlation 0.1, AR(1) 0.3, t₅ tails, GARCH (0.05, 0.9).
Three runs (seeds 0–29, 100–119, 200–259), logged to the ledger as
`validation-calibration`, tag `synthetic`. **These runs used the HAC-based
formula at stage 1, not the bootstrap, so their threshold values are not
registered.** They settled design choices, which the real calibration
inherits:

- **Stage 4: BH across survivors.** It beat the deflated Sharpe in every run;
  charging the deflated Sharpe the full searched count cut power from 0.47 to
  0.08 (run 1).
- **Stage 2: no gate, no separate period.** See "Stage 2".
- **Stacking costs real signals.** The naive stack's FDR was 0.00–0.01, but
  it found 0.63–0.73 of real Sharpe-1.0 ideas against the funnel's 0.85–0.93
  (confirmation run, q₄ = 0.50), and 0.03 against 0.18–0.20 at Sharpe 0.5.
- **The baseline needs the bootstrap.** With the formula p-values it ran at
  an FDR of 0.13–0.16 in every setting (60 seeds), up to 12 false discoveries
  in one run; with the bootstrap, 0.067 when nothing is real and 0.089 at 2%
  real (15 seeds).
- **False discoveries cluster.** A shared market factor makes many null
  candidates look good together: most runs had none, a few had 5–10. That is
  why step 4 asks for margin.
- **The holdout is the bottleneck.** At q₄ = 0.50, about 11% of real
  Sharpe-1.0 survivors and about 40% of Sharpe-0.5 survivors failed there.
  Only a longer holdout or live incubation changes that.
- **Funnel vs baseline (Q5) is not settled by simulation.** The bootstrap
  baseline matched the funnel's FDR with more power in the one setting
  checked (0.95 vs 0.85). The funnel's case is its holdout, which guards
  against what the simulation doesn't model: agents adapting to
  search-period scores, which the deepen move already does (#79).

## The scorecard

One row per candidate that reached stage 1, so a reader can see why each one
stopped:

- identity: candidate, hypothesis family, K, generator and version
- per stage: the gate's statistic, its threshold, pass or fail
- graded scores: BY, Holm, `lfdr`, PSR, MinTRL, haircut Sharpe, sensitivity checks
- header for the batch: ledger trial count, search-adjusted FDR estimate, PBO,
  average correlation, the threshold set used and when it was calibrated

A candidate is accepted when it passes every gate. Graded scores explain the
decision; they never overturn it.

## Decisions

Recorded 2026-10-05 and 2026-10-06 from the review of #50; updated 2026-10-21.

| | Question | Decision |
|---|---|---|
| Q1 | #37 and #31 both add BH and BY | Keep #31's functions. #37 is closed; it returns later as a thin wrapper over `evaluate`, bringing its Newey–West p-values from returns |
| Q2 | Stage-1 gate when families exist | Carl's bootstrap max + BH. Local FDR (#54) is a graded score, and replaces the gate only if the harness shows a real power gain at our base rate |
| Q3 | Stage-4 gate: deflated Sharpe, Romano–Wolf or SPA | **Proposed from calibration:** BH across the survivors' holdout p-values; the deflated Sharpe becomes a graded score (#68) |
| Q4 | Where the search is recorded | The factor store, for lineage; the ledger, for trials with computed performance. **Not implemented yet:** a per-trial record of whether a result was shown to the agent. Results reach the agent through the deepen scorer (#79), which records no such exposure; that audit is a follow-up |
| Q5 | Calibration target | A flat 10% end-to-end FDR, a false discovery being an accepted family with no FF5 + Momentum alpha (2026-11-28). The baseline (BH on the bootstrap family p-values, #67) decided until the funnel beat it; the funnel with stage 3 decides from 2026-11-28 |
| — | Where stage 2's fresh data comes from | **Proposed from calibration:** no separate period; stage 2 reports graded robustness checks and the holdout confirms (#68) |
| — | Stage 3's gate is the spanning alpha test | **To confirm** with its owner. α₃ is calibrated for this test (2026-11-28); a different test would need its own calibration |
| — | Stage 3's frequency: monthly anomaly portfolios or daily factors (#75) | **Daily** (#75): Fama–French five factors plus momentum first; Chen & Zimmermann's monthly anomaly portfolios considered later. α₃ = 0.05 registered for the daily test (2026-11-28) |
| — | Funnel or bootstrap baseline as the deciding rule | **The funnel, with stage 3** (registered 2026-11-28): once factor premia count as false, the baseline's worst FDR is 0.83. Before that, the baseline for crsp-v1 (2026-11-16) |
| — | Thresholds per run or frozen | **Frozen** (2026-11-28): calibrated once over an envelope of structures; a run outside the envelope goes to a person before it is scored |

## What this page changes, and what it doesn't

Every method keeps its owner, module and tests. The contract in
[`../validation.md`](../validation.md) is unchanged: a performance matrix in,
graded scores out, trial counts from the ledger, a null-calibration test and a
power test for every method. What changes is which output decides: the
funnel table in `../validation.md` now names this page's gates instead of its
earlier strictness column (BH at 0.10–0.20 at stage 1; the deflated or haircut
Sharpe with the full trial count at stage 4; thresholds tuned to a
miss-to-false-discovery ratio), which calibration replaced.
