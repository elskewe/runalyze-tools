import json
import pickle

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from perfect_clothing import assumptions


def predict(input_data: dict):
    """Predicts the best outfit for the given input data.

    Args:
        input_data (dict): The input data with the keys specified in assumptions.INPUT_COLUMNS
    """
    model, candidate_outfits = load_data()
    best_outfits = recommend_best(pd.DataFrame(input_data, index=[1]), model, candidate_outfits, top_k=100)
    table = Table("Rank", *best_outfits.columns.to_list(), title="Best Outfits")
    for i, row in best_outfits.iterrows():
        table.add_row(f"{i+1}.", *(str(e) for e in row.to_list()))

    console = Console()
    console.print(table)


def load_data(model_filename=assumptions.MODEL_FILENAME,
              candidate_outfits_filename=assumptions.CANDIDATE_OUTFITS_FILENAME):
    with open(model_filename, "rb") as f:
        model = pickle.load(f)
    with open(candidate_outfits_filename, encoding="utf-8") as f:
        candidate_outfits = json.load(f)
    return model, candidate_outfits


def score_outfits(input_data: pd.DataFrame, outfit_encoding: list[dict[str, int]], model) -> np.ndarray:
    """Scores the given outfit for the given input data"""
    # repeats the relevant columns of `input_data` `len(outfit_encoding)` times and then merges the
    # outfits s.t. the result has the same number of rows as there are entries (i.e. outfits) in
    # `outfit_encoding`
    x = pd.concat([input_data[assumptions.INPUT_COLUMNS.keys()]]*len(outfit_encoding), ignore_index=True) \
        .join(pd.DataFrame(outfit_encoding).drop(["n_worn", "race_only", "last_worn"], axis=1))
    return model.predict_proba(x)


def recommend_best(input_data: pd.DataFrame, model, candidate_outfits, top_k=1, *,
                   percentages=True) -> pd.DataFrame:
    """Rank outfits by their mean probabilities across rows with the same race status.

    Use top_k=None for all outfits and percentages=False for raw probabilities.
    """
    if input_data["is_race"].nunique(dropna=False) != 1:
        raise ValueError("Provide at least one row and use the same race status for all rows.")
    is_race = input_data["is_race"].iloc[0]
    # only score outfit with a necessary race clothing item if it is a race
    valid_outfits = assumptions.valid_outfits(candidate_outfits, is_race)
    probabilities = [
        score_outfits(input_data.iloc[[i]], valid_outfits, model)
        for i in range(len(input_data))
    ]
    ranked = rank_outfits(valid_outfits, np.mean(probabilities, axis=0), is_race)[:top_k]
    return format_percentages(ranked) if percentages else ranked


def format_percentages(rankings: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with probabilities and their difference in whole percentages."""
    df = rankings.copy()
    for col in df.columns:
        if col.startswith("P(") or col in ["Δ"]:
            df[col] = df[col].transform(lambda x: int(x*100))
    return df


def rank_outfits(valid_outfits, probs: np.ndarray, is_race: bool) -> pd.DataFrame:
    """Rank eligible outfits using unrounded probabilities in candidate order."""
    labels = list(assumptions.TEMPERATURE_LABEL_MAPPING)
    df = pd.DataFrame([{"outfit": assumptions.outfit_to_string(outfit, True),
                        "n": outfit["n_worn"], "P(ok)": p[labels.index("ok")],
                        "P(kalt)": p[labels.index("zuKaltAngezogen")], "P(warm)": p[labels.index("zuWarmAngezogen")],
                        "zuHeiss": assumptions.can_outfit_be_zuHeiss(outfit, is_race)}
                       for outfit, p in zip(valid_outfits, probs, strict=True)])
    df["Δ"] = df["P(warm)"] - df["P(kalt)"]
    df["zuHeiss"] = df.pop("zuHeiss")
    return df.sort_values("P(ok)", ignore_index=True, key=df["Δ"].abs().sub)
