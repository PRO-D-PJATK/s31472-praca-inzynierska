# Changelog

Changes in the experiments and deviations from the plan, newest first.

## 2026-12-14 - target model (pilot)

- Added to the pilot comparison: LightGBM on B+K (tuned and with default settings) and logistic regression on B+K with default settings. The regression on B+K separates the effect of the features from the effect of the model, because LightGBM on B was weaker than the regression.
- Change for the main run: recaptures and moves that answer a check are no longer hard positions (`features.hard_skip_recaptures_checks: true` in main.yaml). In the pilot they were 38.9% of hard positions and were played faster than other moves, so K3 did not measure thinking time in hard positions. The engine stage saves `in_check` and `best_recapture` for every move. The pilot keeps the old definition (false in pilot.yaml).

## 2026-12-07 - pilot (test phase)

Differences between config/pilot.yaml and config/main.yaml:

- Engine depth 12 instead of 14, as in the fallback plan for a too long analysis. Check at depth 14 (20 accounts, 3 games each, 1816 moves): the same best move in 73.1% of positions, account B2 correlation 0.98, B1 correlation 0.79. The main run stays at depth 14.
- Features only for N = 10.
- Cross-validation (5 folds, 5 repetitions) with weights for clean accounts (1.6% flagged) instead of one split with 6150 clean test accounts. The pilot has too few accounts for that split.
- Abandoned games are not removed, because the downloaded parts have no Termination column. Games with the result "*" are removed. Termination has to be added in download.py before the main run.
- Sample: all flagged accounts with 10-49 games (179, the plan assumed 200) and 700 clean ones drawn with seed 0. After the game filters 138 flagged accounts have 10 games. To shorten the engine run, only these 138 and 200 clean accounts (seed 0) were analysed.
- Logistic regression gets log(1 + B2): B2 skewness is 1.12 and the rule set before the analysis was a log for skewness above 1.
- Python 3.13 instead of 3.12. The versions in requirements.txt install on both.

## 2026-12-06 - EDA

- After the whole month is downloaded, the number of flagged accounts in the main pool is estimated as 1.6% of the accounts with at least 50 games. If it is clearly below 500, the data period is extended.
- Flags are fetched for all accounts of the pool, not only for the beginning of the alphabetical list (now 17998 accounts).
