"""
typing_preprocessing.py
Handles missing value imputation and boundary validation for typing benchmark records.
"""

import pandas as pd


def preprocess_typing(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate typing benchmark data."""
    df_clean = df.copy()

    numeric_cols = df_clean.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    if "session_duration_sec" in df_clean.columns:
        df_clean["session_duration_sec"] = df_clean["session_duration_sec"].clip(lower=1.0)
    if "total_keystrokes" in df_clean.columns:
        df_clean["total_keystrokes"] = df_clean["total_keystrokes"].clip(lower=1.0)
    if "typing_pauses" in df_clean.columns:
        df_clean["typing_pauses"] = df_clean["typing_pauses"].clip(lower=0.0)

    return df_clean
