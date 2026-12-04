# Parity mismatch: "seconds since previous event" and same-second transactions

The parity test (`make parity`) replays 50,000 events through the online feature
path and compares every feature with the offline path. It passes with the
current code. This report describes one mismatch it catches: computing
`card_secs_since_prev` offline with SQL `LAG`, which is the textbook form and
the one in the build guide. The mismatch was reproduced by swapping that form
into the offline builder, running the test, and reverting.

## Symptom

With `LAG` in the offline builder, `make parity` fails:

```
slice: 50,000 events from 2018-02-21 16:00:18 to 2018-03-07 19:35:04, 62 same-second rows
                 feature  compared  mismatches  mismatch_rate
             card_cnt_1h     50000           0        0.00000
            card_cnt_24h     50000           0        0.00000
             card_cnt_7d     50000           0        0.00000
         card_amt_sum_1h     50000           0        0.00000
        card_amt_sum_24h     50000           0        0.00000
         card_amt_sum_7d     50000           0        0.00000
        card_amt_mean_7d     50000           0        0.00000
    card_secs_since_prev     50000          36        0.00072
email_distinct_cards_24h     50000           0        0.00000
       card_amt_ratio_7d     50000           0        0.00000
FAIL: worst mismatch rate 0.000720
```

One feature disagrees, on 36 of 50,000 events (0.072%). Nine features agree
exactly. The table shows the ten features that existed when this was run; the
account features were added afterwards and are covered by the same test.

## Cause

The offline expression was:

```sql
DATE_DIFF('second',
  LAG(event_time) OVER (PARTITION BY card_id ORDER BY event_time, event_id),
  event_time)
```

`LAG` returns the previous row in the ordering. When two events of one card
have the same timestamp, the second one's previous row is its twin, so the
result is 0 seconds.

The online path asks Redis for the card's latest event time strictly before the
current event's time, so the twin is not visible and the result is the gap to
the last earlier event.

An example from the slice, card `17188_299`:

| event_id | event_time | Offline with `LAG` | Online |
|---|---|---|---|
| 3277182 | 2018-02-21 18:46:25 | 396 | 396 |
| 3277183 | 2018-02-21 18:46:25 | 0 | 396 |

The count of 36 is fully explained by this. The slice has 62 same-second rows
in 26 groups (20 pairs, 3 triples, 2 of four, 1 of five). The first row of each
group agrees, and the other 62 − 26 = 36 rows get 0 from `LAG`.

Neither answer is wrong as arithmetic. They implement different rules, and the
rule had not been stated for this feature. The window features already followed
"two events with the same timestamp do not see each other"; `LAG` quietly broke
it for one feature.

The online behaviour is the one a live system can guarantee. Two transactions
in the same second can arrive in either order, so whether the second one "sees"
the first would depend on arrival order, which the offline path cannot
reproduce.

## Fix

1. The rule is stated once, at the top of `src/fraudrt/features/definitions.py`:
   "previous" means the latest event of the entity with a strictly earlier
   time.
2. The offline builder computes the feature as the latest event time in a
   window that ends one microsecond before the current row, the same frame the
   other features use:

   ```sql
   EPOCH(event_time) - EPOCH(MAX(event_time) OVER (
     PARTITION BY card_id ORDER BY event_time
     RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING))
   ```

3. `make parity` then reports 0 mismatches for every feature and prints `PASS`.

The five-event case in `tests/conftest.py` contains a same-second pair, so the
unit tests for both builders also pin this behaviour.

## What this says about the test design

- **The slice matters.** The first 50,000 events of the dataset contain only 4
  same-second rows; the slice used has 62. A parity test on a handful of events
  would have passed with the fault in place.
- **The tolerance on the mismatch rate is zero.** Floating-point noise is
  already absorbed by `numpy.isclose` (the largest difference seen in any sum
  was about 3e-11), so any remaining mismatch is a difference in logic. As a
  second experiment, excluding the start edge of each window in the offline
  SQL (an event exactly one hour earlier is dropped) gave between 2 and 4
  mismatches per card feature on this slice, a rate of 0.004% to 0.008%. A
  tolerance of 0.01% would have let that through.
- **Rules were written before code.** The boundary and value rules were agreed
  and written into `definitions.py` before either builder existed, which is why
  the first full run passed. The mismatch above is what the same project looks
  like when one rule is left implicit.
