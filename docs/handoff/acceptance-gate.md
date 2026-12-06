# Testing handoff: the acceptance gate

The acceptance gate (QUANTIT-23..36, Cal's workstream) arrives as a stack of
small PRs. Each one adds its rows here. Long vetting detail is in each PR's
description.

## 1. What this adds
- **Dated funnel statistics** (QUANTIT-34): `capstone/funnel.py` with
  `family_statistics` (periods cut by date), `holdout_statistics` (stage 4's
  input alone) and `best_by_family`. `calibration.family_statistics` now maps
  its simulated periods to dates and calls it. Tests: `tests/test_funnel.py`.
- **Stages 1-3 and the thresholds** (QUANTIT-32): `Thresholds` (checked when
  built, `stage1` a field, default "rho" as on `main`), `thresholds_dict`
  (plain data to register), `screen` (stages 1-3, no holdout),
  `stage1_pvalues`, `run_funnel`. `calibration` re-exports them.
- **The scorecard** (QUANTIT-35): `capstone/scorecard.py`, the row and
  header shape (`SCORECARD_COLUMNS`, `GateHeader`, `TrialScope`,
  `GateResult`) and the report (`write_report`/`read_report`, JSON + CSV).
- **Registration** (QUANTIT-33): `capstone/gate.py`, `GateConfig` (hashed
  from its content), `register` (logs it to the ledger once, tag "gate"),
  `required_n_boot` and the input checks a run makes first.
- **Graded scores** (QUANTIT-35): `capstone/grading.py`, reported and never
  read back into a decision.
- **The run** (QUANTIT-34): `gate.run_gate`. Refuses an unregistered or
  changed config (`GateNotRegistered`) and a config whose holdout was already
  looked at (`HoldoutAlreadyOpened`); needs a named `authorizer`, recorded in
  the `gate-holdout-look` ledger entry written before the holdout provider is
  called. Stages 1-3 get the search period only; stage 3 is measured only when the
  config registers a factor frame and `alpha3` (`s3_measured`). Tests: `tests/test_gate_run.py`.
- **Holdout inputs** (QUANTIT-34): the provider's answer is checked on
  arrival (exactly the requested variants, registered holdout dates only,
  finite); a survivor with fewer holdout returns than the registered minimum
  coverage (`min_holdout_coverage`, default half the holdout's business days;
  `gate.required_holdout_obs`) is not tested: it fails stage 4, stays in the
  stage-4 family at p = 1, and its `ho_n_obs` is on the scorecard. Tests:
  `tests/test_gate_holdout_inputs.py`; the decision matrix (null and planted
  markets on iid, `rho` and `ar1` data), scorecard, report and expected-mean
  tests are in `tests/test_gate_decisions.py`.
- **The decision rule** (QUANTIT-34): `run_gate` takes a `DecisionRule`
  (a field of the config; `gate.load_registered` reads it, with the config, from
  `scripts/gate_crsp_v1.json`) and **`accepted` follows it**. crsp-v1's file has the
  baseline (Q5, 2026-11-16; superseded by the frozen funnel set in
  `docs/validation/framework.md`, which `config/e2e_crsp.toml` registers): BH at q = 0.05 on the family bootstrap p-values, so
  `accepted` is `s1_stat <= q`. The funnel's own verdict (every stage passed,
  at the config's q1 / q4) stays on the scorecard as `funnel_pass`, reported
  beside it and never deciding; under a `funnel` rule the two columns are
  equal. The rule used is in the look entry and the header (`decision_rule`).
  The rule is a hashed field of the config: changing it or its q changes the hash.
  Tests: `tests/test_gate_decision_rule.py`.
- **Stage 3** (spanning alpha): with `factors_digest` and `thresholds.alpha3`
  registered, `run_gate(..., factors=frame)` refuses a frame whose digest
  (`gate.factors_frame_digest`) differs, or that lacks a search date, before
  stage 1 and any look; tests each stage-2 survivor's chosen variant as an
  excess return; BH-adjusts the one-sided alpha p across the families tested
  (each p first adjusted for the family's k, since choosing the best Sharpe also chooses a high alpha); `s3_stat` is that adjusted p against `alpha3`.
  Tests: `tests/test_gate_stage3.py`.
- Not yet: the power header.

## 2. Contract
- Input: a performance matrix (dates x variants, `docs/validation.md`) and a
  hypothesis label per variant.
- Stages 1-3 read dates up to `search_end` only. A frame with later dates is
  refused unless `holdout_start` (> `search_end`) is passed explicitly.
- `holdout_statistics` reads only the columns it is asked for.
- Errors: `TypeError` without a date index; `ValueError` for unordered
  dates, an empty period, a holdout that does not follow the search, or a
  variant with no hypothesis label.
- `screen` never reads `ho_*`. Stage 1 refuses a missing family p-value
  (BH would drop it); stage 4 refuses a live candidate with no holdout
  statistics. Stage 3 passes through unless the config registers a factor frame.
- `run_gate` takes no default authorizer and ships no holdout provider: the
  caller supplies both. A blank authorizer, a failed input check, too few
  ledger trials or a failed stage 1-3 raise before the look, so none of them
  spends it; once the look is logged the config cannot be run again.
- A holdout that reaches 2021 on non-synthetic data opens only under an
  authorized `holdout_authority` protocol naming exactly the stage-3 survivors
  (`gate.stage3_survivors`); the provider then gets the look's access as a
  fourth argument. `pipeline.score` prepares the protocol and runs the gate. A
  protocol binds the `capstone` code and library versions: prepare it on the
  code that will score, and change nothing until the look. The real-data provider is
  `pipeline.holdout_returns.HoldoutReturns` (rehearsed against the search matrix
  before the protocol is saved, and again before the look), in
  `tests/test_pipeline_holdout_returns.py`.
  Tests: `tests/test_gate_holdout_protocol.py`, `tests/test_pipeline_score.py`.
- A config with only one of `factors_digest` and `alpha3`, or a frame that
  does not match the digest, is refused.
- Real data cannot search the holdout: unless `data_version` is "synthetic",
  `GateConfig` refuses a `search_end` on or after `gate.HOLDOUT_OPENS`
  (2021-01-01, where `docs/validation.md` starts the holdout), when it is
  built, so such a config can't be registered or run. A test keeps this
  constant and the docs' date equal.
- `GateConfig`'s default thresholds use stage 1 on the bootstrap family
  maximum (`Thresholds()` itself still defaults to "rho", as on `main`).
- A config's hash is SHA-256 of its canonical JSON, equal in every process.
  The gate's ledger entries are tagged "gate" and never counted as trials.
- The report is standard JSON (NaN as null) and reads back to the same
  result; `read_report` refuses an accepted list the scorecard disagrees with.

## 3. How it was vetted

| Check | How | Result | Reproduce with |
|---|---|---|---|
| Unit tests | `tests/test_funnel.py`, 73 tests | pass | `pytest -q tests/test_funnel.py` |
| Holdout blindness | shock holdout dates, compare stage-1/2 numbers | unchanged | `pytest -q tests/test_funnel.py -k only_search` |
| Calibration unchanged | old vs new `calibration.family_statistics`, 4 sets x 2 `n_boot` x 2 designs | exactly equal | see the PR description |
| Scorecard and report | `tests/test_scorecard.py`, 9 tests (14 cases), hand-built result | pass, pandas 3.1 and 2.2 | `pytest -q tests/test_scorecard.py` |
| Registration | `tests/test_gate.py`, 16 tests (27 cases), `tmp_path` ledger | pass | `pytest -q tests/test_gate.py` |
| Calibration runs unchanged | old vs new `run_funnel`/`run_naive_stack`/`gates_alone`, 96 settings | exactly equal | see the PR description |
| pandas 3 | all-NaN family, nothing passes the naive stack | no warning | `pytest -q tests/test_funnel.py -k Pandas3` |

## 4. Provenance
Ported from Cal's development sandbox. Cut there-only pieces: the
`validation/` package layout (see the split-`evaluate.py` Topic).

## 5. Known limits
- A family with one variant still fails in `average_correlation` (as on
  `main`); a follow-up gives it rho 0.
- Reviewer: check that nothing before stage 4 can read a holdout date.

## 6. Public-repo safety
Synthetic data only; no data, credentials, paths or ledger.
