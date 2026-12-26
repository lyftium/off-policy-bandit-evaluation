# Off-policy evaluation of recommendation policies

![CI](https://github.com/lyftium/off-policy-bandit-evaluation/actions/workflows/ci.yml/badge.svg)

**Abstract.** A candidate recommendation policy can be scored on logs from another policy before traffic is spent on an A/B test, but only if the estimator and its uncertainty are reported together. This note compares the direct method (DM), inverse propensity weighting (IPW), self-normalized IPW (SNIPW), and doubly robust (DR) estimation on the public Open Bandit Dataset, then scores candidate policies on a chronological holdout. On 1,374,327 uniform-random rounds, DM produced a narrow 95% percentile bootstrap interval that missed the independently logged Bernoulli Thompson Sampling click-through rate. IPW, SNIPW, and DR intervals covered that logged rate. A narrow interval is therefore not, by itself, evidence of an accurate policy estimate. Holdout estimates, including a higher point estimate for per-slot popularity than for the logger, are offline values with wide intervals. They are not observed A/B lift.

**Keywords:** off-policy evaluation, contextual bandits, inverse propensity weighting, doubly robust estimation, bootstrap, Open Bandit Dataset, SQL

[Demo](docs/DEMO.md) · [Benchmark report](BENCHMARK.md) · [Raw results](results.json) · [SQL results](sql/RESULTS.md)

## Method

The data are ZOZOTOWN fashion interactions from the [Open Bandit Dataset](https://research.zozo.com/data_release/open_bandit_dataset.zip) (Saito et al., 2021; CC BY 4.0). Two logs are used. `random/all` is a uniform policy over 80 items and 3 positions, propensity 1/80, with 1,374,327 rounds and observed CTR 0.0034693344. `bts/all` is production Bernoulli Thompson Sampling, with 12,357,200 rounds and observed CTR 0.0049532256. Estimators, the chronological split, and the experiment driver live in this repository. The Open Bandit Pipeline (`obp`) supplies the production policy's action distribution.

Three experiments share seed 0 and 200 percentile bootstrap resamples. Recorded campaign runtime is 880.5 seconds.

1. **E1.** Estimate the value of the BTS policy from the separate uniform log with DM, IPW, SNIPW, and DR. Compare each estimate and its 95% interval with the independently logged BTS CTR. That reference is itself a finite-sample logged rate, not simulated ground truth.
2. **E2.** Sort by time. Learn on the first 70% and evaluate on the last 412,299 rounds. Candidates are per-slot popularity, a model-greedy policy, and the production BTS policy, plus the uniform logger. The reward model is a two-fold cross-fitted gradient-boosted tree, so DR does not score a row with the fold that trained on it. Those folds are random. The chronological cut applies to policy learning and evaluation, not to every model component.
3. **E3.** Replay ε-greedy (ε = 0.1) and LinUCB (α = 0.1 and α = 0.5) on the uniform log, and compare their matched-round CTR intervals with a random policy.

## Results

Figures are the published tables in [BENCHMARK.md](BENCHMARK.md) and [docs/DEMO.md](docs/DEMO.md), taken from [`results.json`](results.json) at seed 0. They are not recomputed here. Where a shorter README rounding and a longer benchmark printing both exist, the longer printing is shown.

### E1 — logged BTS CTR from the uniform log

Reference CTR 0.0049532256 over 12,357,200 BTS-logged rounds.

| Estimator | Estimate | 95% bootstrap interval | Relative error | Covers logged reference |
|---|---:|---:|---:|:---:|
| DM | 0.0046488242 | [0.0046472094, 0.0046506684] | 0.0614552 | No |
| IPW | 0.0046919879 | [0.0043817785, 0.0050221995] | 0.0527409 | Yes |
| SNIPW | 0.0046918482 | [0.0043933221, 0.0050145840] | 0.0527691 | Yes |
| DR | 0.0046667640 | [0.0043658894, 0.0049896832] | 0.0578334 | Yes |

The previously printed relative errors 6.15%, 5.27%, 5.28%, and 5.78% are the same four fractions. DM's interval misses the logged reference. The other three cover it.

### E2 — chronological holdout

Last 30%: 412,299 rounds. Logger on-policy CTR 0.0035896279. Reward-model held-out AUC 0.6257459. DR estimates and intervals are as printed in BENCHMARK.md. SNIPW point estimates are as printed in the demo table.

| Candidate | SNIPW | DR | DR 95% interval |
|---|---:|---:|---:|
| Uniform logger | 0.0035896 | 0.0035754568 | [0.0034095377, 0.0037650814] |
| Per-slot popularity | 0.0074488 | 0.0074187275 | [0.0051796771, 0.0097141861] |
| Model-greedy (GBDT) | 0.0049981 | 0.0046308559 | [0.0026488497, 0.0062632914] |
| Production Bernoulli-TS | 0.0048751 | 0.0048322489 | [0.0043243128, 0.0053845525] |

Popularity's point estimate sits above the logger. About 1/80 of logged rounds match a target slot-item action, and the popularity interval is wide. In these estimates the popularity baseline is above greedy selection on the reward model. That is an A/B candidate, not realized lift. Additional digits and the SNIPW intervals already stored in `results.json` are left in that file rather than re-rounded here.

### E3 — replay on the uniform log

| Policy | Matched rounds | CTR estimate | 95% interval |
|---|---:|---:|---:|
| Random | 16,993 | 0.0036485612 | [0.0027055258, 0.0047078209] |
| ε-greedy 0.1 | 14,747 | 0.0047467281 | [0.0035261409, 0.0059673154] |
| LinUCB α=0.1 | 12,044 | 0.0044835603 | [0.0033211558, 0.0056501162] |
| LinUCB α=0.5 | 11,781 | 0.0044987692 | [0.0033104151, 0.0057720058] |

Point estimates for the learners sit above random. The intervals overlap, so the differences are not a conclusive ranking. Figures: [`figures/`](figures/).

## SQL on the same logs

Eight SQLite queries summarise the same `random/all` and `bts/all` extracts: logger volume and CTR, propensity inputs, slot and item splits, daily rates, the chronological 70/30 cut, hashed `user_feature_0` rates, and slot-item support. They are descriptive counts and rates. They do not replace the estimator campaign above. Measured tables, the command, and dataset hashes are in [`sql/RESULTS.md`](sql/RESULTS.md) and [`sql/results.json`](sql/results.json).

This run used publisher ZIP SHA-256 `e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78` (412,931,917 bytes; VERSION `08/18/2020 Open Bandit Dataset 1.0`) and SQLite 3.45.1. Runtime 112.4 seconds.

| Query | Measured result |
|---|---|
| Logger volume | `random/all`: 1,374,327 rounds, 4,768 clicks, CTR 0.0034693344. `bts/all`: 12,357,200 rounds, 61,208 clicks, CTR 0.0049532256. |
| Propensities | Random propensity is 0.0125 on every row. BTS propensity ranges from 0.000001 to 0.95424 (27,951 distinct values; mean 0.1094312494). |
| Chronological holdout | Last 30% of `random/all`: 412,299 rounds, CTR 0.0035896279. |
| Item exposure | Random item rounds 16,325–18,184. BTS item rounds 8,546–1,351,176. |
| Slot-item cells | Both logs cover 240 cells. One BTS cell has zero clicks. Random minimum cell count 5,122. |

Logged round counts, CTRs, slot CTRs, item-CTR range, and the holdout CTR match the campaign inputs already stored in `results.json`. The E1–E3 estimator tables were left unchanged.

## Limits

- Public fashion-click logs only. No live A/B result and no customer production log.
- Offline estimates depend on the behavior policy, the logged propensities, and overlap. Limited support for a target action widens the candidate-policy intervals.
- The E1 reference CTR has its own finite-sample uncertainty.
- The chronological split is for policy learning and evaluation. The cross-fitted reward-model folds are random.
- Code fix after the recorded campaign: E2 holdout DR now scores the holdout with a reward model fit on the first 70% only (`holdout_q`), instead of slicing the E1 cross-fit over the full log, whose random folds let holdout labels score other holdout rows. E3 replay now matches on (item, slot): a policy that returns an `(item, slot)` pair matches only when both equal the logged item and position, while an item-only policy decides for the slot of the event being replayed. The recorded `results.json`, figures, and tables above were produced before this fix and were not regenerated; a rerun of the seed-0 campaign will change the E2 DR values, and the E3 values only for policies that return a slot.
- The SQL note pins ZIP and CSV SHA-256 values for this run. The estimator campaign still has no full dependency lock. Continuous integration runs unit, schema, and SQL-fixture tests, not the 1.37M-row campaign and not the full SQL load.
- SQL rates are observed log summaries. Hashed user features are not demographic labels. A rare `user_feature_0` level has 12 clicks.

## Reproduction

Python 3.10+. Unit tests do not download the dataset.

```bash
python -m pip install -e ".[dev]"
pytest -q
```

The published seed-0 campaign is optional. The dataset ZIP reported 412,931,917 bytes via HTTP HEAD on November 6, 2026; this SQL run measured the same byte count. Expanded size depends on the archive, so allow several GB. The archive is the publisher's. Inspect it and extract only that public dataset. Walkthrough: [`docs/DEMO.md`](docs/DEMO.md).

```bash
python -m pip install -e ".[dev,experiments]"
curl -LO https://research.zozo.com/data_release/open_bandit_dataset.zip
unzip open_bandit_dataset.zip -d data/
PYTHONPATH=src python scripts/run_experiments.py --data data/open_bandit_dataset
python scripts/run_sql_analysis.py --data data/open_bandit_dataset --zip data/open_bandit_dataset.zip
```

Expected: a regenerated `results.json` consistent with the published seed-0 values, apart from documented environment and version differences. The full estimator campaign was not re-run for this note. The SQL command writes [`sql/results.json`](sql/results.json); this run's measured tables are in [`sql/RESULTS.md`](sql/RESULTS.md).

Saito et al. (2021), *Open Bandit Dataset and Pipeline*. Li et al. (2010), *A Contextual-Bandit Approach to Personalized News Article Recommendation*. Li et al. (2011), *Unbiased Offline Evaluation of Bandit Algorithms*. Dudík et al. (2011), *Doubly Robust Policy Evaluation and Learning*.

[Demo](docs/DEMO.md) · [Benchmark report](BENCHMARK.md) · [Raw results](results.json) · [SQL results](sql/RESULTS.md) · [Release metadata](releases/example-obd-seed0.json) · [MIT license](LICENSE)
