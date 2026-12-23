"""One row per real player, with a unique display name."""


def unique_players(df):
    """Keep each player's best-scoring record and tell namesakes apart.

    A player who changed clubs mid-season has several rows. Two different players can also
    share a name, so players are identified by name and birth year, and namesakes are shown
    as "Name (birth year)".
    """
    df = (df.sort_values("adjusted_scouting_score", ascending=False, na_position="last", kind="stable")
            .drop_duplicates(subset=["player", "birth_year"], keep="first")
            .reset_index(drop=True))
    shared = df["player"].duplicated(keep=False) & df["birth_year"].notna()
    df.loc[shared, "player"] = [f"{n} ({int(y)})" for n, y in zip(df.loc[shared, "player"], df.loc[shared, "birth_year"])]
    return df


def matrices_match(matrices, df):
    """True if every similarity row still points at the same player. The cache is stored by row number."""
    rows = [(i, n) for m in matrices.values() for i, n in zip(m["indices"], m["player_names"])]
    names = df["player"].to_dict()
    expected = int(df["position_group"].isin(list(matrices)).sum())
    return len(rows) == expected and all(names.get(i) == n for i, n in rows)
