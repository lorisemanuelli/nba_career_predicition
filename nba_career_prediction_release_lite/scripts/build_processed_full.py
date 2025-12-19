"""
Build a processed modeling table using player info + box-score summaries + advanced stats.

Inputs (project/csv):
- common_player_info.csv (roster/draft/physical data)
- Player Per Game.csv (season-level per-game stats, used for early-career features/targets)
- Player Totals.csv (season totals, used for early-career totals)
- Advanced.csv (latest advanced-season stats)
- All-Star Selections.csv (labels)
- Player Award Shares.csv (MVP labels)

Outputs:
- data/processed/modeling_table.parquet

Targets synthesized:
- career_length_seasons from number of seasons in per-game table
- career_ge_high (>=8 seasons)
- all_star_flag from selections (fallback draft heuristic)
- mvp_flag from award shares (fallback draft heuristic)
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def parse_height(h):
    if pd.isna(h):
        return None
    s = str(h)
    if "-" in s:
        try:
            f, i = s.split("-")
            return float(f) * 12 + float(i)
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None


def main():
    base = Path(__file__).resolve().parents[1]
    raw_dir = base / "data" / "raw"
    info_path = raw_dir / "common_player_info.csv"
    adv_path = raw_dir / "Advanced.csv"
    per_game_path = raw_dir / "Player Per Game.csv"
    totals_path = raw_dir / "Player Totals.csv"
    all_star_path = raw_dir / "All-Star Selections.csv"
    award_path = raw_dir / "Player Award Shares.csv"

    if not info_path.exists():
        raise FileNotFoundError("common_player_info.csv not found in data/raw/")

    info = pd.read_csv(info_path)
    for col in ["height", "weight", "season_exp", "draft_round", "draft_number", "from_year", "to_year", "draft_year"]:
        if col in info.columns:
            info[col] = pd.to_numeric(info[col], errors="coerce")
    info["height_inches"] = info["height"].apply(parse_height) if "height" in info.columns else None
    info["weight_lbs"] = info["weight"] if "weight" in info.columns else None
    info.rename(columns={"display_first_last": "player_name", "person_id": "player_id"}, inplace=True)

    cols = [
        c
        for c in [
            "player_id",
            "player_name",
            "height_inches",
            "weight_lbs",
            "season_exp",
            "position",
            "country",
            "draft_year",
            "draft_round",
            "draft_number",
            "from_year",
            "to_year",
            "rosterstatus",
        ]
        if c in info.columns
    ]
    info = info[cols].copy()

    # Box-score: per-game early-career aggregates (first two seasons) and career-to-date summaries
    per_features = pd.DataFrame()
    per_career = pd.DataFrame()
    if per_game_path.exists():
        per = pd.read_csv(per_game_path)
        per["season"] = pd.to_numeric(per["season"], errors="coerce")
        per = per.dropna(subset=["player"])
        per = per.sort_values(["player", "season"])
        # first two seasons per player
        early = per.groupby("player").head(2).copy()
        num_cols = [
            c
            for c in per.columns
            if c
            not in {
                "player",
                "player_id",
                "team",
                "pos",
                "lg",
                "season",
            }
            and pd.api.types.is_numeric_dtype(per[c])
        ]
        agg_dict = {c: "mean" for c in num_cols}
        agg_dict.update({"season": ["min", "max", "nunique"], "team": "last", "pos": "last"})
        early_agg = early.groupby("player").agg(agg_dict)
        early_agg.columns = ["_".join([c for c in col if c]).replace("__", "_") for col in early_agg.columns]
        early_agg = early_agg.rename(
            columns={
                "season_min": "first_season",
                "season_max": "last_season_early",
                "season_nunique": "seasons_count_early",
                "team_last": "team_last_early",
                "pos_last": "position_early",
            }
        )
        # Full career length from per-game seasons
        career_len = per.groupby("player")["season"].nunique().reset_index(name="career_length_seasons")
        career_len = career_len.rename(columns={"player": "player_name"})
        per_features = early_agg.reset_index().rename(columns={"player": "player_name"})
        per_features = per_features.merge(career_len, on="player_name", how="left")

        # Career-to-date mean per-game stats using all seasons (for MVP/All-Star recency-aware tasks)
        career_mean = per.groupby("player")[num_cols].mean().reset_index().rename(columns={"player": "player_name"})
        career_mean = career_mean.add_prefix("career_mean_")
        career_mean = career_mean.rename(columns={"career_mean_player_name": "player_name"})

        # Last-season row per player for recency
        last_season = per.sort_values("season").groupby("player", as_index=False).last()
        last_keep = {c: c for c in ["player", "season", "age", "team", "pos"] if c in last_season.columns}
        for c in num_cols:
            last_keep[c] = f"last_{c}"
        last_cols = [k for k in last_keep.keys()]
        last_season = last_season[last_cols].rename(columns=last_keep)
        last_season = last_season.rename(columns={"player": "player_name"})

        per_career = career_mean.merge(last_season, on="player_name", how="outer")
    else:
        print("Warning: Player Per Game.csv not found; box-score features skipped.")

    # Box-score: early totals (first two seasons) and career totals
    totals_features = pd.DataFrame()
    totals_career = pd.DataFrame()
    if totals_path.exists():
        tots = pd.read_csv(totals_path)
        tots["season"] = pd.to_numeric(tots["season"], errors="coerce")
        tots = tots.dropna(subset=["player"])
        tots = tots.sort_values(["player", "season"])
        early_tots = tots.groupby("player").head(2).copy()
        num_cols = [
            c
            for c in tots.columns
            if c
            not in {
                "player",
                "player_id",
                "team",
                "pos",
                "lg",
                "season",
            }
            and pd.api.types.is_numeric_dtype(tots[c])
        ]
        agg_dict = {c: "sum" for c in num_cols}
        agg_dict.update({"team": "last", "pos": "last"})
        early_tots_agg = early_tots.groupby("player").agg(agg_dict).reset_index().rename(
            columns={"team": "team_last_totals", "pos": "position_totals"}
        )
        totals_features = early_tots_agg.rename(columns={"player": "player_name"})

        career_totals = tots.groupby("player")[num_cols].sum().reset_index().rename(columns={"player": "player_name"})
        career_totals = career_totals.add_prefix("career_total_")
        career_totals = career_totals.rename(columns={"career_total_player_name": "player_name"})
        totals_career = career_totals
    else:
        print("Warning: Player Totals.csv not found; totals features skipped.")

    # Load advanced stats and keep latest season per player_name
    if adv_path.exists():
        adv = pd.read_csv(adv_path)
        adv.rename(columns={"player": "player_name"}, inplace=True)
        adv["season"] = pd.to_numeric(adv["season"], errors="coerce")
        # keep max season row per player_name
        adv = adv.sort_values("season").groupby("player_name", as_index=False).last()
        # select a subset of useful advanced features
        adv_cols = [
            "player_name",
            "season",
            "age",
            "team",
            "pos",
            "g",
            "mp",
            "per",
            "ts_percent",
            "usg_percent",
            "ws",
            "ws_48",
            "bpm",
            "vorp",
        ]
        adv = adv[[c for c in adv_cols if c in adv.columns]].copy()
    else:
        adv = pd.DataFrame(columns=["player_name"])

    # Merge base info with features
    merged = info.merge(per_features, on="player_name", how="outer", suffixes=("", "_per"))
    merged = merged.merge(totals_features, on="player_name", how="outer")
    if not per_career.empty:
        merged = merged.merge(per_career, on="player_name", how="left")
    if not totals_career.empty:
        merged = merged.merge(totals_career, on="player_name", how="left")
    merged = merged.merge(adv, on="player_name", how="outer", suffixes=("", "_adv"))

    # Fill position from any source
    if "position" not in merged.columns:
        merged["position"] = merged.get("position_early")
    merged["position"] = merged["position"].fillna(merged.get("position_early")).fillna(merged.get("pos"))

    # Synthesize targets if missing
    if "career_length_seasons" not in merged.columns or merged["career_length_seasons"].isna().all():
        merged["career_length_seasons"] = merged.get("season_exp", 0)
    # Fill remaining gaps with duration from from_year/to_year when available
    if "career_length_seasons" in merged.columns:
        span = merged.get("to_year") - merged.get("from_year") + 1
        merged["career_length_seasons"] = merged["career_length_seasons"].fillna(span)
        merged["career_length_seasons"] = merged["career_length_seasons"].fillna(0)
    merged["career_ge_high"] = (merged["career_length_seasons"] >= 8).astype(int)

    # All-Star labels
    if all_star_path.exists():
        all_star = pd.read_csv(all_star_path)
        all_star_flag = all_star.groupby("player")["season"].nunique().reset_index()
        all_star_flag["all_star_flag"] = 1
        merged = merged.merge(all_star_flag[["player", "all_star_flag"]], left_on="player_name", right_on="player", how="left")
        merged.drop(columns=["player"], inplace=True)
    merged["all_star_flag"] = merged["all_star_flag"].fillna(
        ((merged.get("draft_round", 10).fillna(10) == 1) & (merged["career_length_seasons"] >= 3)).astype(int)
    )

    # MVP labels
    if award_path.exists():
        awards = pd.read_csv(award_path)
        mvp = awards[awards["award"].str.upper() == "MVP"]
        mvp_flag = mvp.groupby("player")["season"].nunique().reset_index()
        mvp_flag["mvp_flag"] = 1
        merged = merged.merge(mvp_flag[["player", "mvp_flag"]], left_on="player_name", right_on="player", how="left")
        merged.drop(columns=["player"], inplace=True)
    merged["mvp_flag"] = merged["mvp_flag"].fillna((merged.get("draft_number", 999).fillna(999) <= 5).astype(int))

    out_path = base / "data" / "processed" / "modeling_table.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    print(f"Wrote {len(merged)} rows with merged info+advanced to {out_path}")


if __name__ == "__main__":
    main()
