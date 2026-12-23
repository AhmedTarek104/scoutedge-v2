"""Did ScoutEdge's picks go up in value? A look-ahead test.

Decision date: 31 July 2025, after the 2024/25 season that ScoutEdge's stats cover.
Outcome: change in Transfermarkt value by the latest update between mid-September 2025 and February 2026.

    python src/growth.py --build    rebuild the dataset (needs data/raw, not in the repo)
    python src/growth.py            run the test on data/validation/growth_dataset.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW, FINAL, OUT = ROOT / "data" / "raw", ROOT / "data" / "final", ROOT / "data" / "validation"
DATASET = OUT / "growth_dataset.csv"

BIG_RISE = 0.20          # "a clear rise" means at least +20%
SHORTLIST = 0.10         # shortlist = top 10% of players
REPEATS, FOLDS = 10, 10
KEEP = ["player", "team", "league_clean", "position_group", "age", "minutes", "raw_scouting_score"]


def build():
    """Join 2024/25 stats to valuations before and after the decision date, by player ID."""
    players = pd.read_csv(FINAL / "players_final.csv", low_memory=False)
    mapping = pd.read_csv(RAW / "fbref_tm_mapping.csv", encoding="utf-8", encoding_errors="replace")
    mapping["fbref_id"] = mapping.UrlFBref.str.extract(r"/players/([a-f0-9]{8})/")
    mapping["tm_id"] = pd.to_numeric(mapping.UrlTmarkt.str.extract(r"/spieler/(\d+)")[0])
    mapping = mapping.dropna(subset=["fbref_id", "tm_id"]).drop_duplicates("fbref_id")
    born = pd.read_csv(RAW / "players.csv", usecols=["player_id", "date_of_birth"], parse_dates=["date_of_birth"])

    df = players.merge(mapping[["fbref_id", "tm_id"]], on="fbref_id")
    df = df.merge(born.rename(columns={"player_id": "tm_id"}), on="tm_id")
    # Names can collide, so the birth year must agree between the two sources.
    df = df[(df.date_of_birth.dt.year - df.birth_year).abs() <= 1]
    df = df.sort_values("minutes", ascending=False).drop_duplicates("tm_id")

    values = pd.read_csv(RAW / "player_valuations.csv", parse_dates=["date"]).sort_values("date")

    def value_between(start, end):
        window = values[(values.date >= start) & (values.date <= end)]
        return df.tm_id.map(window.groupby("player_id").market_value_in_eur.last() / 1e6)

    df["value_2024"] = value_between("2024-01-01", "2024-08-31")
    df["value_start"] = value_between("2025-05-01", "2025-07-31")
    df["value_end"] = value_between("2025-09-15", "2026-02-28")
    df = df[(df.value_start > 0) & (df.value_end > 0)]
    OUT.mkdir(exist_ok=True)
    df[KEEP + ["value_2024", "value_start", "value_end"]].sort_values("player").to_csv(DATASET, index=False)
    print(f"Saved {len(df)} players to {DATASET}")


def features(df, with_performance):
    x = pd.DataFrame({"age": df.age, "age_sq": df.age ** 2, "log_value": np.log(df.value_start)}, index=df.index)
    momentum = np.log(df.value_start / df.value_2024)
    x["momentum"], x["momentum_missing"] = momentum.fillna(0), momentum.isna().astype(float)
    x = x.join(pd.get_dummies(df.league_clean).astype(float))
    if with_performance:
        x["minutes"], x["scouting_score"] = df.minutes, df.raw_scouting_score
    return x


def out_of_sample(x, y, repeats=REPEATS):
    """Average prediction for each player from models that never saw that player."""
    pred = np.zeros(len(x))
    for seed in range(repeats):
        for train, test in KFold(FOLDS, shuffle=True, random_state=seed).split(x):
            model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 3, 10)))
            pred[test] += model.fit(x.iloc[train], y[train]).predict(x.iloc[test]) / repeats
    return pred


def top(score):
    return np.argsort(-np.asarray(score), kind="stable")[: int(SHORTLIST * len(score))]


def describe(growth):
    return {"players": len(growth), "median_change_pct": round(100 * float(np.expm1(np.median(growth))), 1),
            "rose_pct": round(100 * float((growth > 0).mean()), 1),
            "rose_20_pct": round(100 * float((growth >= np.log(1 + BIG_RISE)).mean()), 1)}


def evaluate(df):
    growth = np.log(df.value_end / df.value_start).to_numpy()
    typical = df.groupby("position_group").value_start.transform("median")
    old_label = (df.value_start < 0.7 * typical).to_numpy()
    scores = {
        "youngest": -df.age.to_numpy(),
        "scouting_score_only": df.raw_scouting_score.to_numpy(),
        "market_model": out_of_sample(features(df, False), growth),
        "growth_model": out_of_sample(features(df, True), growth),
    }
    result = {"all_players": describe(growth), "old_undervalued_label": describe(growth[old_label])}
    for name, s in scores.items():
        result[name] = {**describe(growth[top(s)]), "rank_correlation": round(float(pd.Series(s).corr(pd.Series(growth), method="spearman")), 3)}

    rng, big = np.random.default_rng(7), growth >= np.log(1 + BIG_RISE)
    boot = {"growth_model": [], "extra_over_market_model": []}
    for _ in range(2000):
        i = rng.integers(0, len(df), len(df))
        g = big[i][top(scores["growth_model"][i])].mean()
        boot["growth_model"].append(g)
        boot["extra_over_market_model"].append(g - big[i][top(scores["market_model"][i])].mean())
    result["rose_20_pct_95ci"] = {k: [round(100 * float(v), 1) for v in np.percentile(b, [2.5, 97.5])] for k, b in boot.items()}
    return result, scores["growth_model"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    if ap.parse_args().build:
        build()
    df = pd.read_csv(DATASET)
    result, score = evaluate(df)
    picks = df.assign(growth_score=pd.Series(score).rank(pct=True).mul(100).round(1),
                      change_pct=(100 * (df.value_end / df.value_start - 1)).round(1))
    picks.sort_values("growth_score", ascending=False).to_csv(OUT / "growth_picks.csv", index=False)
    (OUT / "growth_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(picks.sort_values("growth_score", ascending=False)[["player", "team", "age", "value_start", "value_end", "change_pct"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
