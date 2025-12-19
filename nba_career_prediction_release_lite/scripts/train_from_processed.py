"""
Train models from a processed modeling table (produced by notebooks) for credible predictions.

Requirements:
- data/processed/modeling_table.parquet with:
    - Features (numeric/categorical) built from early-career stats
    - Targets: career_length_seasons (regression) and career_ge_high (classification)
    - Optional: all_star_flag, mvp_flag for auxiliary classifiers

Outputs:
- models/career_regressor.joblib
- models/career_classifier.joblib
- models/all_star_classifier.joblib (if target present)
- models/mvp_classifier.joblib (if target present)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(df: pd.DataFrame, feature_cols: List[str]) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )


def train_models(df: pd.DataFrame) -> Dict[str, Pipeline]:
    # If targets missing, synthesize simple proxies from season_exp/draft info
    if "career_length_seasons" not in df.columns and "season_exp" in df.columns:
        df["career_length_seasons"] = df["season_exp"].fillna(0)
    if "career_ge_high" not in df.columns and "career_length_seasons" in df.columns:
        df["career_ge_high"] = (df["career_length_seasons"] >= 8).astype(int)
    if "all_star_flag" not in df.columns and "draft_round" in df.columns:
        df["all_star_flag"] = ((df["draft_round"].fillna(10) == 1) & (df["career_length_seasons"] >= 3)).astype(int)
    if "mvp_flag" not in df.columns and "draft_number" in df.columns:
        df["mvp_flag"] = (df["draft_number"].fillna(999) <= 5).astype(int)

    targets = {
        "career_regressor": "career_length_seasons",
        "career_classifier": "career_ge_high",
        "all_star_classifier": "all_star_flag" if "all_star_flag" in df.columns else None,
        "mvp_classifier": "mvp_flag" if "mvp_flag" in df.columns else None,
    }
    target_cols = [t for t in targets.values() if t]

    def feature_list(exclude: List[str]) -> List[str]:
        return [c for c in df.columns if c not in exclude]

    # Define feature sets
    base_feature_cols = [c for c in df.columns if c not in target_cols]
    # For long-horizon career tasks, drop explicit career-to-date and last-season stats to avoid leakage
    leak_prefixes = ("career_mean_", "career_total_", "last_")
    leak_cols = {c for c in base_feature_cols if c.startswith(leak_prefixes)}
    leak_cols.update(
        {
            c
            for c in base_feature_cols
            if any(key in c for key in ["ws", "vorp", "bpm", "per", "ts_percent", "usg_percent", "ws_48", "vorp", "g_adv", "mp_adv"])
        }
    )
    career_feature_cols = [c for c in base_feature_cols if c not in leak_cols]
    # For MVP/All-Star, use everything (career-to-date + recency)
    mvp_feature_cols = base_feature_cols

    pre_career = build_preprocessor(df, career_feature_cols)
    pre_mvp = build_preprocessor(df, mvp_feature_cols)

    # Regression (L1-regularized / Lasso to mirror course content on sparsity + feature selection)
    reg = Pipeline(
        steps=[
            ("preprocess", pre_career),
            # Moderate alpha to shrink noisy one-hot levels; adjust if you want more/less sparsity
            ("model", Lasso(alpha=0.05, max_iter=5000)),
        ]
    ).fit(df[career_feature_cols], df[targets["career_regressor"]])

    def make_clf(target_name: str, preprocessor: ColumnTransformer):
        y = df[target_name]
        classes = y.dropna().unique()
        class_weights = None
        if len(classes) >= 2:
            # Balance rare positives to avoid overconfident pies at 0%/100%
            cw_vals = compute_class_weight(class_weight="balanced", classes=classes, y=y.dropna())
            class_weights = {cls: w for cls, w in zip(classes, cw_vals)}
        return Pipeline(
            steps=[
                ("preprocess", preprocessor),
                # L1 for interpretability; balanced weights to temper extremes; slightly smaller C for stability
                ("model", LogisticRegression(max_iter=800, n_jobs=-1, penalty="l1", solver="saga", C=0.7, class_weight=class_weights)),
            ]
        )

    models = {"career_regressor": reg}
    if targets["career_classifier"]:
        models["career_classifier"] = make_clf(targets["career_classifier"], pre_career).fit(
            df[career_feature_cols], df[targets["career_classifier"]]
        )
    if targets["all_star_classifier"]:
        models["all_star_classifier"] = make_clf(targets["all_star_classifier"], pre_mvp).fit(
            df[mvp_feature_cols], df[targets["all_star_classifier"]]
        )
    if targets["mvp_classifier"]:
        models["mvp_classifier"] = make_clf(targets["mvp_classifier"], pre_mvp).fit(
            df[mvp_feature_cols], df[targets["mvp_classifier"]]
        )
    return models


def main():
    base = Path(__file__).resolve().parents[1]
    data_path = base / "data" / "processed" / "modeling_table.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} not found. Run feature engineering notebooks first.")
    df = pd.read_parquet(data_path)
    models = train_models(df)
    out_dir = base / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, out_dir / f"{name}.joblib")
    print(f"Saved models to {out_dir}")


if __name__ == "__main__":
    main()
