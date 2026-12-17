import pandas as pd


def _format_transactions_to_text(df: pd.DataFrame) -> pd.DataFrame:
    """Converts real tabular transaction columns into descriptive NLP sentences."""
    df = df.copy()

    def amount_tier(amt: float) -> str:
        if amt < 10:
            return "micro_amount"
        elif amt < 50:
            return "low_amount"
        elif amt < 250:
            return "medium_amount"
        return "high_amount"

    hours = pd.to_datetime(df["trans_date_trans_time"]).dt.hour
    time_of_day = hours.apply(
        lambda h: "late_night" if (h >= 22 or h <= 5) else "daytime"
    )

    clean_merchant = df["merchant"].str.replace("fraud_", "", regex=False)
    clean_category = df["category"].str.replace("_", " ", regex=False)

    df["text"] = (
        df["amt"].apply(amount_tier)
        + " "
        + clean_category
        + " merchant "
        + clean_merchant
        + " city "
        + df["city"]
        + " "
        + time_of_day
    )
    return df[["text", "is_fraud"]]


def load_real_baseline_and_drift(
    train_csv: str = "data/fraudTrain.csv",
    test_csv: str = "data/fraudTest.csv",
    sample_size: int = 4000,
):
    """Loads 100% real dataset records and splits fraud types to create natural drift."""
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)

    # 1. Baseline (Month 1): Normal transactions + Physical POS fraud
    base_legit = df_train[df_train["is_fraud"] == 0].sample(
        n=int(sample_size * 0.9), random_state=42
    )
    base_fraud = df_train[
        (df_train["is_fraud"] == 1)
        & (df_train["category"].str.endswith("_pos"))
    ].sample(n=int(sample_size * 0.1), random_state=42)

    df_baseline = _format_transactions_to_text(
        pd.concat([base_legit, base_fraud]).sample(frac=1, random_state=42)
    )

    # 2. Normal Live Batch (No Drift): Same distribution from test set
    norm_legit = df_test[df_test["is_fraud"] == 0].sample(
        n=int(sample_size * 0.9), random_state=99
    )
    norm_fraud = df_test[
        (df_test["is_fraud"] == 1)
        & (df_test["category"].str.endswith("_pos"))
    ].sample(n=int(sample_size * 0.1), random_state=99)

    df_normal_live = _format_transactions_to_text(
        pd.concat([norm_legit, norm_fraud]).sample(frac=1, random_state=99)
    )

    # 3. Drifted Live Batch (Real Attack Shift): Fraudsters shift to Online (_net) fraud
    drift_legit = df_test[df_test["is_fraud"] == 0].sample(
        n=int(sample_size * 0.9), random_state=77
    )
    drift_fraud = df_test[
        (df_test["is_fraud"] == 1)
        & (df_test["category"].str.endswith("_net"))
    ].sample(n=int(sample_size * 0.1), random_state=77)

    df_drifted_live = _format_transactions_to_text(
        pd.concat([drift_legit, drift_fraud]).sample(frac=1, random_state=77)
    )

    return df_baseline, df_normal_live, df_drifted_live
