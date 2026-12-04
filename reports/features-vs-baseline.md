# Engineered features against the raw baseline

Step 7 of weekend 2: retrain the untuned LightGBM model with the engineered
features and compare with the raw-column baseline on validation.

## Result

Validation window: 2018-04-01 to 2018-05-01, 83,571 events, fraud rate 3.41%.
A random model's PR-AUC is 0.0341.

| Feature set | Features | PR-AUC | Recall at 1% FPR | PR-AUC, 3 sampled runs |
|---|---|---|---|---|
| raw (the baseline) | 12 | 0.2453 | 0.1937 | 0.2461 to 0.2561 |
| raw + card | 21 | 0.2495 | 0.2000 | 0.2494 to 0.2524 |
| raw + card + email | 22 | 0.2475 | 0.1937 | 0.2394 to 0.2451 |
| raw + account | 21 | 0.2852 | 0.2235 | 0.2679 to 0.2838 |
| raw + card + account | 30 | 0.2843 | 0.2323 | 0.2690 to 0.2771 |
| raw + all | 31 | 0.2779 | 0.2200 | 0.2626 to 0.2684 |

Produced by `make train-features`; each row is a run in MLflow named
`lightgbm-<feature set>`.

The PR-AUC and recall columns are one model with LightGBM's default settings,
which is fully deterministic. The last column trains three more models with 80%
row and column sampling and different seeds, and gives the lowest and highest
PR-AUC. It shows how much a score moves by chance: about ±0.005 for the
baseline.

## Reading it

**The first ten features did not help.** "raw + card + email" is the feature
set the build guide suggests: counts, sums and a mean per `card_id` over three
windows, seconds since the card's previous event, the amount ratio, and
distinct cards per email domain. Its default-settings PR-AUC is 0.0022 above
the baseline, which is inside the noise, and its sampled runs are all below the
baseline's. This is a null result, not an improvement.

Two causes:

- **`card_id` is coarse.** It is `card1` + `addr1`, which groups many real
  cards. One value had 191 transactions in a single hour. Activity counted on
  that key mostly measures how busy the group is.
- **The email-domain feature does not carry over in time.** For a domain such
  as `gmail.com`, the count of distinct cards in 24 hours follows overall
  traffic. The model gives it weight in training, and the pattern does not hold
  in the validation month. Adding it lowers the score in every comparison
  above.

**The account features are a real gain.** The same eight activity features
keyed on `account_id` raise PR-AUC from 0.2453 to 0.2852 and recall at 1% FPR
from 0.1937 to 0.2235. The lowest sampled run (0.2679) is above the baseline's
highest (0.2561), so the gain is larger than the noise.

`account_id` is `card_id` plus (transaction day − `D1`). `D1` appears to count
days since the card was first seen, which makes that difference constant for
one card. The dataset does not document `D1`, so this is an inference, and the
size of the gain is the main evidence for it.

**More features is not better here.** Adding the card features to the account
features changes little, and adding the email feature lowers the score.

## Decision

The feature set to carry forward is **raw + account** (21 columns): the best
PR-AUC, the fewest features among the strong sets, and the clearest margin over
the baseline.

All 19 engineered features stay defined in `features/definitions.py` and
covered by the parity test. Choosing which of them the model uses is a
modelling decision, made on validation.

## Limits

- The frozen test was not used. These are validation figures.
- Nothing was tuned. Both models use default hyperparameters.
- The choice among six feature sets was made on the validation month, so the
  winning figure is slightly optimistic. The frozen test gives the unbiased
  figure at final reporting.
- The features do not use labels, so label delay does not affect them.
