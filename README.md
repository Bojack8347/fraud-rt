Time: TransactionDT is seconds from an unknown reference point, so you choose a fixed base date (for example 2017-12-01) and add the seconds to it to get event_time.
Entity key: the data has no account ID, so you build one as card_id = card1 + "_" + addr1. This is an approximation of "one card".

Second entity key: account_id = card_id + "_" + (transaction day - D1), where transaction day is TransactionDT // 86400. D1 is an undocumented column that appears to count days since the card was first seen, so this value is the same for every event of one card and separates cards that share card1 and addr1. That reading of D1 is inferred from the data, not documented by the dataset. Where D1 is missing (0.2% of rows) the last part of the key is "NA". The key gives 217,850 accounts against 39,974 card_id values.

Feature results: see reports/features-vs-baseline.md. Parity between the online and offline feature paths: see reports/parity-mismatch.md.
