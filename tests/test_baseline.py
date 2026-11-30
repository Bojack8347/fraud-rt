import pandas as pd

from fraudrt.training.baseline import fit_categories, prepare


def make_frame(product_codes: list) -> pd.DataFrame:
    n = len(product_codes)
    return pd.DataFrame(
        {
            "TransactionAmt": [10.0] * n,
            "card1": [1000] * n,
            "card2": [100.0] * n,
            "card3": [150.0] * n,
            "card5": [226.0] * n,
            "addr1": [315.0] * n,
            "addr2": [87.0] * n,
            "ProductCD": product_codes,
            "card4": ["visa"] * n,
            "card6": ["debit"] * n,
            "P_emaildomain": ["gmail.com"] * n,
            "R_emaildomain": ["gmail.com"] * n,
            "isFraud": [0] * n,
        }
    )


def test_unseen_category_becomes_missing():
    train = make_frame(["W", "C"])
    later = make_frame(["W", "H"])

    categories = fit_categories(train)
    X, _ = prepare(later, categories)

    assert not X["ProductCD"].isna().iloc[0]
    assert X["ProductCD"].isna().iloc[1]