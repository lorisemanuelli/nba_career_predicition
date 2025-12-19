"""
Streamlit app for interactive NBA career projections.

- Fuzzy name matching (RapidFuzz) to handle partial/approximate queries.
- Shows predictions from pre-trained models (if available) and nearest historical analogs.
- Displays simple probability bars and a radar-like comparison.

Prereqs:
  - data/processed/modeling_table.parquet
  - models/ (joblib files) e.g., career_classifier.joblib, all_star_classifier.joblib, mvp_classifier.joblib, career_regressor.joblib
Run:
  streamlit run app/interactive_app.py
"""
from __future__ import annotations

import pathlib
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime
from rapidfuzz import process
from sklearn.neighbors import NearestNeighbors


@st.cache_resource
def load_data_and_models():
    base = pathlib.Path(__file__).resolve().parents[1]
    data_path = base / "data" / "processed" / "modeling_table.parquet"
    df = None
    if data_path.exists():
        df = pd.read_parquet(data_path)
    models: Dict[str, object] = {}
    model_dir = base / "models"
    if model_dir.exists():
        for name in ["career_classifier", "all_star_classifier", "mvp_classifier", "career_regressor"]:
            fpath = model_dir / f"{name}.joblib"
            if fpath.exists():
                try:
                    models[name] = joblib.load(fpath)
                except Exception:
                    pass
    return df, models


def fuzzy_match(name: str, candidates: List[str], limit: int = 5):
    """Return top fuzzy matches using RapidFuzz."""
    if not name:
        return []
    results = process.extract(name, candidates, limit=limit, score_cutoff=60)
    return [r[0] for r in results]


def build_feature_matrix(df: pd.DataFrame, exclude: Optional[List[str]] = None):
    exclude = set(exclude or [])
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols].copy()
    # Simple median imputation to handle NaNs for neighbors/models
    medians = X.median(numeric_only=True)
    X = X.fillna(medians)
    means = X.mean()
    stds = X.std().replace(0, 1)
    X = (X - means) / stds
    return X, feature_cols, medians, means, stds


def transform_row_for_nn(row: pd.Series, feature_cols: List[str], medians: pd.Series, means: pd.Series, stds: pd.Series):
    vec = row.reindex(feature_cols).copy()
    vec = vec.fillna(medians)
    vec = (vec - means) / stds
    return vec.values.reshape(1, -1)


def plot_probabilities(probs: Dict[str, float]):
    labels = list(probs.keys())
    values = list(probs.values())
    fig = px.bar(
        x=values,
        y=labels,
        orientation="h",
        range_x=[0, 1],
        text=[f"{v:.2f}" for v in values],
        color=labels,
        color_discrete_sequence=px.colors.sequential.Viridis,
    )
    fig.update_layout(
        title="Prediction probabilities",
        showlegend=False,
        height=350,
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font_color="white",
    )
    fig.update_traces(textposition="outside")
    return fig


def calibrate_prob(p: float, prior: float = 0.05, temp: float = 1.8, cap: float = 0.85) -> float:
    """Temperature-scale and shrink probabilities toward a prior to avoid unrealistic 0/100%."""
    p = float(p)
    p_clip = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p_clip / (1 - p_clip))
    logit_adj = logit / temp
    p_temp = 1 / (1 + np.exp(-logit_adj))
    p_blend = 0.5 * prior + 0.5 * p_temp
    return float(np.clip(p_blend, 0, cap))


def softmax(x: np.ndarray, temp: float = 1.2) -> np.ndarray:
    x = np.array(x, dtype=float)
    if x.size == 0:
        return x
    x = x - np.max(x)
    exps = np.exp(x / temp)
    denom = exps.sum()
    return exps / denom if denom > 0 else np.zeros_like(exps)


def plot_probabilities_pie(probs: Dict[str, float]):
    labels = list(probs.keys())
    values = list(probs.values())
    if not values:
        return go.Figure()
    # If only one probability, show its complement as well
    if len(values) == 1:
        p = values[0]
        labels = [labels[0], "remainder"]
        values = [p, max(0.0, 1.0 - p)]
    fig = px.pie(
        names=labels,
        values=values,
        color=labels,
        color_discrete_sequence=px.colors.sequential.Viridis,
        hole=0.35,
    )
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(
        title="Probability mix",
        showlegend=True,
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font_color="white",
    )
    return fig


def plot_radar(player_vec: pd.Series, analogs: pd.DataFrame, feature_cols: List[str], top_n: int = 5):
    """Simple radar comparing player to top-N analogs (normalized)."""
    cols = feature_cols[: min(6, len(feature_cols))]  # limit to 6 for readability
    if not cols:
        return go.Figure()
    df = pd.concat(
        [player_vec[cols].rename("Selected Player"), analogs.head(top_n)[cols].T],
        axis=1,
    ).fillna(0)
    # Normalize 0-1
    df_norm = (df - df.min()) / (df.max() - df.min() + 1e-6)
    fig = go.Figure()
    for col in df_norm.columns:
        fig.add_trace(
            go.Scatterpolar(r=df_norm[col].values, theta=cols, fill="toself", name=col)
        )
    fig.update_layout(title="Early-career feature radar (normalized)", polar=dict(radialaxis=dict(visible=True)))
    return fig


def project_career_totals(row: pd.Series, predicted_years: Optional[float]) -> Optional[pd.DataFrame]:
    """Conservative projection of career totals using per-game stats with decline."""
    if predicted_years is None:
        return None
    cols = [c for c in ["pts_mean", "reb_mean", "ast_mean", "min_mean"] if c in row.index]
    # If we don't have per-game stats, fall back to position-based averages
    if not cols or all(pd.isna(row.get(c, np.nan)) for c in cols):
        pos = str(row.get("position", "unknown")).upper()
        defaults = {
            "PG": {"pts_mean": 15, "reb_mean": 3, "ast_mean": 6, "min_mean": 30},
            "SG": {"pts_mean": 17, "reb_mean": 4, "ast_mean": 4, "min_mean": 31},
            "SF": {"pts_mean": 16, "reb_mean": 6, "ast_mean": 4, "min_mean": 32},
            "PF": {"pts_mean": 15, "reb_mean": 8, "ast_mean": 3, "min_mean": 30},
            "C": {"pts_mean": 14, "reb_mean": 9, "ast_mean": 2, "min_mean": 29},
        }
        fallback = defaults.get(pos, defaults["SF"])
        for k, v in fallback.items():
            row[k] = row.get(k, v) if pd.notna(row.get(k, np.nan)) else v
        cols = list(fallback.keys())
    games_per_season = 70  # conservative average
    years = int(np.clip(np.ceil(predicted_years), 3, 15))
    decay = 0.94  # decline after year 2
    totals = {c.replace("_mean", "_total"): 0.0 for c in cols}
    for y in range(1, years + 1):
        factor = 1.0 if y <= 2 else decay ** (y - 2)
        for c in cols:
            per_game = row.get(c, np.nan)
            if pd.notna(per_game):
                totals[c.replace("_mean", "_total")] += per_game * games_per_season * factor
    totals = {k: round(v, 1) for k, v in totals.items() if not pd.isna(v)}
    if not totals:
        return None
    return pd.DataFrame([totals])


def project_career_curve(row: pd.Series, predicted_years: Optional[float], stat: str = "pts_mean"):
    """Return a conservative per-year cumulative projection for a chosen stat."""
    if predicted_years is None:
        return None
    per_game = row.get(stat, np.nan)
    if pd.isna(per_game):
        return None
    years = int(np.clip(np.ceil(predicted_years), 3, 15))
    games_per_season = 70
    decay = 0.94
    totals = []
    cum = 0.0
    for y in range(1, years + 1):
        factor = 1.0 if y <= 2 else decay ** (y - 2)
        per_game_year = per_game * factor
        cum += per_game_year * games_per_season
        totals.append({"year": y, "cumulative": round(cum, 1), "per_game": round(per_game_year, 2)})
    return pd.DataFrame(totals)


def select_radar_features(df: pd.DataFrame) -> List[str]:
    """Pick top variance numeric features excluding IDs."""
    exclude = {"player_id", "draft_year", "draft_number", "draft_round"}
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]
    if not numeric_cols:
        return []
    variances = df[numeric_cols].var().sort_values(ascending=False)
    return variances.head(6).index.tolist()


def is_retired(row: pd.Series, current_year: int = 2025) -> bool:
    """Infer retirement from to_year or roster status with defensive checks."""
    # If to_year is very recent (within 2 years), treat as active
    if "to_year" in row and pd.notna(row["to_year"]):
        try:
            to_year = float(row["to_year"])
            if to_year >= current_year - 2:
                return False
            if to_year < current_year - 2:
                return True
        except Exception:
            pass
    if "rosterstatus" in row and pd.notna(row["rosterstatus"]):
        status = str(row["rosterstatus"]).lower()
        if status in {"retired", "former"}:
            return True
        if status in {"active", "1"}:
            return False
    # Default: assume active if uncertain
    return False


def main():
    st.set_page_config(page_title="NBA Career Projection Explorer", layout="wide")
    st.markdown(
        "<h2 style='color:#61dafb'>NBA Career Projection Explorer</h2>",
        unsafe_allow_html=True,
    )
    st.caption("Type a player name (fuzzy-matched) to view predictions, analogs, and projections.")

    df, models = load_data_and_models()
    if df is None:
        st.error("Processed dataset not found. Please create data/processed/modeling_table.parquet.")
        return

    current_year = datetime.now().year

    name_col = "player_name" if "player_name" in df.columns else df.columns[0]
    targets = {
        "survival": "career_ge_high" if "career_ge_high" in df.columns else None,
        "career_length": "career_length_seasons" if "career_length_seasons" in df.columns else None,
        "all_star": "all_star_prob" if "all_star_prob" in df.columns else ("all_star_flag" if "all_star_flag" in df.columns else None),
        "mvp": "mvp_prob" if "mvp_prob" in df.columns else ("mvp_flag" if "mvp_flag" in df.columns else None),
    }
    target_cols = [c for c in targets.values() if c]

    # Compute recent-season priors for calibration (players who played this or last season)
    recent = df.copy()
    if "season" in df.columns:
        recent = df[df["season"] >= current_year - 1]
        if recent.empty:
            recent = df
    mvp_prior = 0.01
    all_star_prior = 0.03
    if targets["mvp"] and targets["mvp"] in recent.columns:
        mvp_prior = float(recent[targets["mvp"]].mean(skipna=True) or mvp_prior)
    if targets["all_star"] and targets["all_star"] in recent.columns:
        all_star_prior = float(recent[targets["all_star"]].mean(skipna=True) or all_star_prior)
    # clamp priors to sane bounds
    mvp_prior = float(np.clip(mvp_prior, 0.001, 0.05))
    all_star_prior = float(np.clip(all_star_prior, 0.01, 0.2))

    # Precompute MVP softmax shares for current/last season so they sum to 1
    mvp_shares = {}
    if "mvp_classifier" in models and targets["mvp"] and "season" in df.columns:
        recent_players = df[df["season"] >= current_year - 1].copy()
        if recent_players.empty:
            recent_players = df.copy()
        feats_recent = recent_players.drop(columns=target_cols, errors="ignore")
        proba = models["mvp_classifier"].predict_proba(feats_recent)[:, 1]
        eps = 1e-6
        logits = np.log(np.clip(proba, eps, 1 - proba) / np.clip(1 - proba, eps, 1 - eps))
        # Focus on top-K candidates to avoid spreading mass across the entire pool
        top_k = min(50, len(logits))
        idx_top = np.argsort(logits)[::-1][:top_k]
        shares = np.zeros_like(logits)
        shares_top = softmax(logits[idx_top], temp=1.1)
        shares[idx_top] = shares_top
        # Renormalize to sum to 1
        s = shares.sum()
        if s > 0:
            shares = shares / s
        mvp_shares = dict(zip(recent_players[name_col], shares))

    # Ensure required categoricals exist for model pipelines
    for required in ["position", "country", name_col]:
        if required not in df.columns:
            df[required] = "unknown"

    # Fill missing categoricals with placeholder
    for col in ["position", "country", name_col]:
        if col in df.columns:
            df[col] = df[col].fillna("unknown")

    # Feature set for models: drop only target columns (keep categoricals like name/position/country)
    model_features_df = df.drop(columns=target_cols, errors="ignore").copy()
    model_feature_cols = list(model_features_df.columns)

    # Numeric-only matrix for nearest neighbors: use the same columns model was trained on, but restrict to numeric
    nn_source = model_features_df.copy()
    X, feature_cols, medians, means, stds = build_feature_matrix(
        nn_source, exclude=[name_col, "player_name", "position", "country"]
    )
    X_medians = medians

    # Precompute neighbor model for analogs
    nn_model = None
    if len(X) >= 5:
        nn_model = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(X)

    col1, col2 = st.columns([2, 1])
    with col1:
        query = st.text_input("Player name (approximate OK)", value="")
        matches = fuzzy_match(query, df[name_col].astype(str).unique().tolist(), limit=5) if query else []
        selected = st.selectbox("Select from matches", options=matches) if matches else None
    with col2:
        st.markdown("**Loaded models:**")
        for k in ["career_regressor", "career_classifier", "all_star_classifier", "mvp_classifier"]:
            st.write(f"- {k}: {'✅' if k in models else '❌'}")

    if selected:
        row = df[df[name_col] == selected].iloc[0:1]
        retired = is_retired(row.squeeze())
        # Use full model feature columns to match training schema (reindex to avoid missing column errors)
        feats = row.reindex(columns=model_feature_cols, fill_value="unknown")
        preds = {}
        predicted_years = None
        analogs = None
        analog_survival = None
        analog_career = None

        st.subheader(f"Predictions for {selected}")
        if retired:
            st.info("Player appears retired; skipping forward projections. Showing analogs and available stats.")
            actuals = {}
            if "career_length_seasons" in row.columns:
                actuals["Career length (actual)"] = float(row["career_length_seasons"].iloc[0])
            elif "season_exp" in row.columns:
                actuals["Career length (season_exp)"] = float(row["season_exp"].iloc[0])
            if actuals:
                st.table(pd.DataFrame(actuals, index=["Actuals"]))
        else:
            if "career_regressor" in models:
                predicted_years = float(models["career_regressor"].predict(feats)[0])
                preds["Career length (yrs)"] = predicted_years
            if "career_classifier" in models:
                preds["Survival prob (>= threshold)"] = calibrate_prob(
                    models["career_classifier"].predict_proba(feats)[0, 1], prior=0.08, temp=2.0, cap=0.9
                )
            if "all_star_classifier" in models:
                preds["All-Star prob"] = calibrate_prob(
                    models["all_star_classifier"].predict_proba(feats)[0, 1], prior=all_star_prior, temp=2.2, cap=0.6
                )
            if "mvp_classifier" in models:
                # Use season-softmax share if available so current-season probabilities sum to 1
                if selected in mvp_shares:
                    preds["MVP prob"] = float(mvp_shares[selected])
                else:
                    preds["MVP prob"] = calibrate_prob(
                        models["mvp_classifier"].predict_proba(feats)[0, 1], prior=mvp_prior, temp=3.0, cap=0.20
                    )
            # Heuristic bump: top draft picks should not be unrealistically low on longevity/survival
            draft_pick_val = None
            if "draft_number" in row.columns:
                try:
                    draft_pick_val = float(row["draft_number"].iloc[0])
                except Exception:
                    draft_pick_val = None
            if draft_pick_val is not None and not np.isnan(draft_pick_val) and draft_pick_val <= 5:
                if predicted_years is not None:
                    preds["Career length (yrs)"] = max(preds.get("Career length (yrs)", predicted_years), 8.0)
                if "Survival prob (>= threshold)" in preds:
                    preds["Survival prob (>= threshold)"] = max(preds["Survival prob (>= threshold)"], 0.55)

            # Compute analogs once and use them for rookie adjustments
            if nn_model is not None:
                vec = transform_row_for_nn(row.squeeze(), feature_cols, medians, means, stds)
                distances, indices = nn_model.kneighbors(vec)
                analogs = df.iloc[indices[0]].copy()
                analogs["distance"] = distances[0]
                if targets["survival"] and targets["survival"] in analogs.columns:
                    analog_survival = float(analogs[targets["survival"]].mean(skipna=True))
                if targets["career_length"] and targets["career_length"] in analogs.columns:
                    analog_career = float(analogs[targets["career_length"]].mean(skipna=True))

            # Rookie-friendly blend with historical analogs
            rookie_flag = False
            if "season_exp" in row.columns:
                try:
                    rookie_flag = float(row["season_exp"].iloc[0]) <= 3
                except Exception:
                    rookie_flag = False
            if not rookie_flag and "career_length_seasons" in row.columns:
                try:
                    rookie_flag = float(row["career_length_seasons"].iloc[0]) <= 3
                except Exception:
                    pass

            if rookie_flag:
                # Use analog quantiles for a more optimistic ceiling
                analog_career_q = None
                analog_survival_q = None
                if analogs is not None:
                    if targets["career_length"] and targets["career_length"] in analogs.columns:
                        analog_career_q = float(analogs[targets["career_length"]].quantile(0.80))
                    if targets["survival"] and targets["survival"] in analogs.columns:
                        analog_survival_q = float(analogs[targets["survival"]].quantile(0.80))

                if analog_career is not None and predicted_years is not None:
                    blended = 0.3 * predicted_years + 0.7 * analog_career
                    if analog_career_q is not None:
                        blended = max(blended, analog_career_q)
                    # modest cap to avoid extreme numbers
                    blended = min(blended, 20.0)
                    preds["Career length (yrs)"] = max(preds.get("Career length (yrs)", blended), blended)
                if analog_survival is not None and "Survival prob (>= threshold)" in preds:
                    blended_s = 0.3 * preds["Survival prob (>= threshold)"] + 0.7 * analog_survival
                    if analog_survival_q is not None:
                        blended_s = max(blended_s, analog_survival_q)
                    blended_s = min(blended_s, 0.99)
                    preds["Survival prob (>= threshold)"] = max(preds["Survival prob (>= threshold)"], blended_s)

        if preds:
            # nicer formatting for small probabilities
            df_preds = pd.DataFrame(preds, index=["Prediction"]).applymap(
                lambda x: round(float(x), 4) if isinstance(x, (float, int, np.floating)) else x
            )
            st.table(df_preds)
            prob_dict = {k: v for k, v in preds.items() if 'prob' in k.lower()}
            survival_dict = {k: v for k, v in prob_dict.items() if "survival" in k.lower()}
            all_star_dict = {k: v for k, v in prob_dict.items() if "all-star" in k.lower()}
            mvp_dict = {k: v for k, v in prob_dict.items() if "mvp" in k.lower()}
            if survival_dict or all_star_dict or mvp_dict:
                c1, c2, c3 = st.columns(3)
                with c1:
                    if survival_dict:
                        st.plotly_chart(plot_probabilities(survival_dict), use_container_width=True)
                with c2:
                    if all_star_dict:
                        st.plotly_chart(plot_probabilities(all_star_dict), use_container_width=True)
                with c3:
                    if mvp_dict:
                        st.plotly_chart(plot_probabilities(mvp_dict), use_container_width=True)
                # Optional pies for accolades
                if all_star_dict or mvp_dict:
                    c4, c5 = st.columns(2)
                    with c4:
                        if all_star_dict:
                            st.plotly_chart(plot_probabilities_pie(all_star_dict), use_container_width=True)
                    with c5:
                        if mvp_dict:
                            st.plotly_chart(plot_probabilities_pie(mvp_dict), use_container_width=True)
        else:
            if not retired:
                st.info("No trained models found; add joblib models to /models.")

        # Projected career totals (rough, uses per-game stats if present) for active players
        if not retired:
            proj = project_career_totals(row.squeeze(), predicted_years)
            if proj is not None:
                st.subheader("Projected career totals (rough estimate)")
                st.dataframe(proj)
                # Plot cumulative points if available
                pts_curve = project_career_curve(row.squeeze(), predicted_years, stat="pts_mean")
                if pts_curve is not None:
                    fig_pts = px.line(
                        pts_curve,
                        x="year",
                        y="cumulative",
                        markers=True,
                        title="Projected cumulative points by season",
                    )
                    fig_pts.update_layout(
                        plot_bgcolor="#0d1117",
                        paper_bgcolor="#0d1117",
                        font_color="white",
                    )
                    st.plotly_chart(fig_pts, use_container_width=True)
            else:
                st.caption("Career totals projection unavailable (missing per-game stat columns).")

        # Nearest analogs (numeric only)
        if nn_model is not None:
            if analogs is None:
                row_numeric = transform_row_for_nn(row.squeeze(), feature_cols, medians, means, stds)
                distances, indices = nn_model.kneighbors(row_numeric)
                analogs = df.iloc[indices[0]].copy()
                analogs["distance"] = distances[0]
            st.subheader("Nearest historical analogs")
            st.dataframe(analogs[[name_col, "distance"]].reset_index(drop=True))

            radar_cols = select_radar_features(df)
            st.plotly_chart(plot_radar(row.squeeze(), analogs, radar_cols), use_container_width=True)
        else:
            st.info("Not enough data to compute analogs.")

    else:
        st.info("Type a player name to begin. Fuzzy matching will suggest close names.")


if __name__ == "__main__":
    main()
