"""Pure pathway-branching table helper retained after CLI archival."""

from __future__ import annotations

import pandas as pd


def truth(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def summarize_branching(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["statistically_sufficient"].map(truth)]
    frame = frame[~frame["pathway"].isin({"unclassified", "not_parent_initiated"})]
    grouped = frame.groupby(
        ["material", "temperature_K", "seed", "pathway"], as_index=False
    )["occurrence"].sum()
    trajectories = grouped[["material", "temperature_K", "seed"]].drop_duplicates()
    pathways = grouped[["material", "temperature_K", "pathway"]].drop_duplicates()
    complete = trajectories.merge(
        pathways, on=["material", "temperature_K"], how="inner"
    ).merge(
        grouped,
        on=["material", "temperature_K", "seed", "pathway"],
        how="left",
    )
    complete["occurrence"] = complete["occurrence"].fillna(0)
    totals = complete.groupby(
        ["material", "temperature_K", "seed"]
    )["occurrence"].transform("sum")
    complete = complete[totals > 0].copy()
    complete["branching_fraction"] = complete["occurrence"] / totals[totals > 0]
    return complete.groupby(
        ["material", "temperature_K", "pathway"], as_index=False
    ).agg(
        branching_fraction=("branching_fraction", "mean"),
        branching_std=("branching_fraction", "std"),
        occurrence=("occurrence", "sum"),
    )
