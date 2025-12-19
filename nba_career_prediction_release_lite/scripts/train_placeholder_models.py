"""
Train placeholder models for the interactive app using available columns.

Targets (synthetic):
- career_length_seasons: use season_exp (or 0 if missing) as regression target.
- career_ge_high: binary survival indicator (season_exp >= 8).
- all_star_flag: proxy from draft_round==1 and season_exp>=3.
- mvp_flag: proxy from draft_number<=5.

These are rough stand-ins to let the app demonstrate functionality.
"""
from __future__ import annotations

import joblib
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression


def load_data():
    base = Path(__file__).resolve().parents[1]
    path = base / "data" / "processed" / "modeling_table.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_parquet(path)
    return df


def build_preprocessor(df, target_cols):
    feature_cols = [c for c in df.columns if c not in target_cols]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
    return preprocessor


def main():
    base = Path(__file__).resolve().parents[1]
    df = load_data()

    # Create synthetic targets
    df["career_length_seasons"] = df.get("season_exp", 0).fillna(0)
    df["career_ge_high"] = (df["career_length_seasons"] >= 8).astype(int)
    df["all_star_flag"] = (
        (df.get("draft_round", 10).fillna(10) == 1) & (df["career_length_seasons"] >= 3)
    ).astype(int)
    df["mvp_flag"] = (df.get("draft_number", 9999).fillna(9999) <= 5).astype(int)

    target_cols = ["career_length_seasons", "career_ge_high", "all_star_flag", "mvp_flag"]
    preprocessor = build_preprocessor(df, target_cols)

    X = df.drop(columns=target_cols)

    # Regression model
    reg = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    reg.fit(X, df["career_length_seasons"])

    # Classification models
    def make_clf(target):
        return Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", LogisticRegression(max_iter=200, n_jobs=-1)),
            ]
        ).fit(X, df[target])

    career_clf = make_clf("career_ge_high")
    all_star_clf = make_clf("all_star_flag")
    mvp_clf = make_clf("mvp_flag")

    out_dir = base / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, out_dir / "career_regressor.joblib")
    joblib.dump(career_clf, out_dir / "career_classifier.joblib")
    joblib.dump(all_star_clf, out_dir / "all_star_classifier.joblib")
    joblib.dump(mvp_clf, out_dir / "mvp_classifier.joblib")
    print(f"Saved models to {out_dir}")


if __name__ == "__main__":
    main()
