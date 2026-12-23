# SQL results — Open Bandit Dataset `all`

Measured with SQLite 3.45.1. Full query output: [`results.json`](results.json).

## Command

```bash
python scripts/run_sql_analysis.py --data data/open_bandit_dataset --zip data/open_bandit_dataset.zip --db data/obd_sql.sqlite --out sql/results.json
```

Runtime on this run: 112.4 seconds.

## Dataset identity

| Artefact | Bytes | SHA-256 |
|---|---:|---|
| Publisher ZIP | 412,931,917 | `e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78` |
| `random/all/all.csv` | 695,501,426 | `f24fdf91e38de41dcd15f2482279358766556be04155b35882e327b465d104b7` |
| `bts/all/all.csv` | 6,321,017,454 | `05ba8416e6626be0dc16ee09a434d736eca1c4c274e10eabe3931521c4aeede2` |

VERSION file: `08/18/2020 Open Bandit Dataset 1.0`. Source: [open_bandit_dataset.zip](https://research.zozo.com/data_release/open_bandit_dataset.zip), CC BY 4.0. Loaded rows: `random/all` 1,374,327; `bts/all` 12,357,200.

The logged round counts and CTRs match the campaign inputs already stored in [`../results.json`](../results.json). Those published estimator tables were not rewritten.

## Q1 — volume and observed CTR

[`01_logger_volume_ctr.sql`](01_logger_volume_ctr.sql)

| Log | Rounds | Clicks | CTR | First timestamp | Last timestamp | Days |
|---|---:|---:|---:|---|---|---:|
| `random/all` | 1,374,327 | 4,768 | 0.0034693344 | 2019-11-24 00:00:00.007365+00:00 | 2019-11-30 23:59:59.408889+00:00 | 7 |
| `bts/all` | 12,357,200 | 61,208 | 0.0049532256 | 2019-11-24 00:00:00.047846+00:00 | 2019-11-30 23:59:59.920907+00:00 | 7 |

## Q2 — logging propensities

[`02_propensity_inputs.sql`](02_propensity_inputs.sql)

| Log | Distinct propensities | Min | Mean | Max | Rounds at 0.0125 | Non-positive |
|---|---:|---:|---:|---:|---:|---:|
| `random/all` | 1 | 0.0125 | 0.0125 | 0.0125 | 1,374,327 | 0 |
| `bts/all` | 27,951 | 0.000001 | 0.1094312494 | 0.95424 | 8,419 | 0 |

The uniform log is exactly 1/80 on every row. The BTS log has a minimum propensity of 1e-6, so inverse-propensity weights on that log can be large.

## Q3 — slot split

[`03_position_rates.sql`](03_position_rates.sql)

| Log | Position | Rounds | Clicks | CTR |
|---|---:|---:|---:|---:|
| `random/all` | 1 | 458,005 | 1,622 | 0.0035414461 |
| `random/all` | 2 | 458,158 | 1,590 | 0.0034704185 |
| `random/all` | 3 | 458,164 | 1,556 | 0.0033961638 |
| `bts/all` | 1 | 4,118,481 | 20,357 | 0.0049428418 |
| `bts/all` | 2 | 4,119,618 | 20,597 | 0.0049997354 |
| `bts/all` | 3 | 4,119,101 | 20,254 | 0.0049170923 |

## Q4 — item support

[`04_item_support.sql`](04_item_support.sql)

| Log | Items | Min item rounds | Max item rounds | Item CTR min | Item CTR median | Item CTR max |
|---|---:|---:|---:|---:|---:|---:|
| `random/all` | 80 | 16,325 | 18,184 | 0.0011475786 | 0.0033213114 | 0.0078407351 |
| `bts/all` | 80 | 8,546 | 1,351,176 | 0.0014464337 | 0.0032838413 | 0.0059724768 |

Random exposure is nearly even. BTS exposure is not: the most logged item has about 158 times the rounds of the least logged item.

## Q5 — daily split

[`05_daily_rates.sql`](05_daily_rates.sql)

| Day | Random rounds | Random CTR | BTS rounds | BTS CTR |
|---|---:|---:|---:|---:|
| 2019-11-24 | 206,619 | 0.0033878782 | 1,871,061 | 0.0048127773 |
| 2019-11-25 | 163,989 | 0.0032197282 | 1,479,442 | 0.0049309131 |
| 2019-11-26 | 179,290 | 0.0038150482 | 1,611,904 | 0.0048793228 |
| 2019-11-27 | 209,738 | 0.0030275868 | 1,881,508 | 0.0051028218 |
| 2019-11-28 | 231,175 | 0.0036682167 | 2,070,362 | 0.0047745274 |
| 2019-11-29 | 200,254 | 0.0034606050 | 1,799,911 | 0.0048146825 |
| 2019-11-30 | 183,262 | 0.0037105346 | 1,643,012 | 0.0054114030 |

## Q6 — chronological 70/30 split of `random/all`

[`06_chrono_holdout.sql`](06_chrono_holdout.sql)

| Split | Rounds | Clicks | CTR |
|---|---:|---:|---:|
| First 70% | 962,028 | 3,288 | 0.0034177799 |
| Last 30% | 412,299 | 1,480 | 0.0035896279 |

The holdout count and CTR match the published E2 logger on-policy values.

## Q7 — hashed `user_feature_0` on `random/all`

[`07_user_feature_rates.sql`](07_user_feature_rates.sql)

| `user_feature_0` | Rounds | Clicks | CTR |
|---|---:|---:|---:|
| `81ce123cbb5bd8ce818f60fb3586bba5` | 728,985 | 2,366 | 0.0032456086 |
| `574464659df0fc5bac579eff2b1fff99` | 485,993 | 1,861 | 0.0038292733 |
| `cef3390ed299c09874189c387777674a` | 152,641 | 529 | 0.0034656482 |
| `4ae385d792f81dde128124a925a830de` | 6,708 | 12 | 0.0017889088 |

The publisher hashes these fields. The rare level has 12 clicks.

## Q8 — slot-item support

[`08_action_position_support.sql`](08_action_position_support.sql)

| Log | Observed cells | Min cell rounds | Max cell rounds | Cells with zero clicks |
|---|---:|---:|---:|---:|
| `random/all` | 240 | 5,122 | 6,383 | 0 |
| `bts/all` | 240 | 1,573 | 496,511 | 1 |

Both logs cover all 80 × 3 slot-item cells. BTS cell counts are uneven, and one BTS cell has no click.

## Limits

- Descriptive SQL on public fashion-click logs. These queries do not recompute DM, IPW, SNIPW, DR, or bootstrap intervals.
- Affinity columns are unused. User features are publisher hashes, not demographic labels.
- Continuous integration runs the SQL on a five-row fixture, not on the 1.37M- and 12.4M-row logs.
- Daily and feature splits are observed rates, not causal effects.
