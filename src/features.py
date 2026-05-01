import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Example feature engineering
    df["area_per_room"] = df["area"] / (df["bedrooms"] + 1)
    df["age_factor"] = df["age"] * 0.1

    return df