"""Run with python -B -m tests.experiments.clothing_calibration from the project root."""

import io
import json
from contextlib import nullcontext
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

from perfect_clothing import assumptions as a, load_data, predict, prepare_data, weather
from perfect_clothing.augment_data import augment_data
from perfect_clothing.train import weight_dates


def activity_sessions(data: pd.DataFrame) -> pd.Series:
    """Group overlapping and adjacent recordings by time alone."""
    times = a.get_utc_time_columns(data["date_time"], data["elapsed_time"].fillna(0))
    ordered = pd.DataFrame(times).sort_values("date_time_utc")
    previous_end = ordered["end_time_utc"].cummax().shift()
    gaps = ordered["date_time_utc"] - previous_end
    return gaps.gt(a.MAX_MERGE_TIME_DIFFERENCE).cumsum().reindex(data.index)


def split_sessions(activities):
    """Keep adjacent segments together regardless of clothing or comfort."""
    activities = sorted(activities, key=lambda row: pd.Timestamp(row["date_time"]))
    times = pd.DataFrame({
        "date_time": [row["date_time"] for row in activities],
        "elapsed_time": [row.get("elapsed_time") for row in activities],
    })
    sessions = [list(group) for _, group in pd.Series(activities).groupby(activity_sessions(times))]
    first, second = int(len(sessions) * .6), int(len(sessions) * .8)
    return [[row for session in reversed(block) for row in reversed(session)]
            for block in (sessions[:first], sessions[first:second], sessions[second:])]


def recorded_only(data, columns):
    # Keep rare outfits in the evaluation and apply the production label mapping.
    data.loc[data["comfort"] == "zuHeiss", "comfort"] = "zuWarmAngezogen"
    return data, columns


def prepare_blocks():
    with open(a.GEOPY_CACHE, encoding="utf-8") as file:
        locations = json.load(file)

    def coordinates(name):
        return locations[name]["latitude"], locations[name]["longitude"]

    fit, calibration, test = split_sessions(load_data.get_data())
    with patch.object(a, "lookup_location", coordinates):
        train, columns = prepare_data.prepare_data(fit)
        with patch.object(prepare_data, "clean_data", recorded_only):
            validation, _ = prepare_data.prepare_data(calibration)
            later, _ = prepare_data.prepare_data(test)

    output = io.StringIO()
    # Keep the production candidate file untouched.
    with patch.object(prepare_data, "open", return_value=nullcontext(output), create=True):
        prepare_data.save_candidate_outfits(train, columns)
    candidates = json.loads(output.getvalue())
    for block in (validation, later):
        for column in columns:
            if column not in block:
                block[column] = 0
    return train, validation, later, columns, candidates


def augmented(data, columns, candidates):
    rows = augment_data(data, columns, candidates)
    return prepare_data.filter_close_activities(rows).drop_duplicates([*a.INPUT_COLUMNS, *columns])


def evaluate(model, test, features):
    probabilities = model.predict_proba(test[features])
    labels = test["comfort_int"].to_numpy()
    observed = labels[:, None] == model.classes_
    print(f"log loss {log_loss(labels, probabilities, labels=model.classes_):.4f}, "
          f"Brier {np.mean(np.sum((probabilities - observed)**2, axis=1)):.4f}")
    print("cold, ok, warm | observed", observed.mean(axis=0), "predicted", probabilities.mean(axis=0))
    bins = pd.cut(probabilities[:, 1], np.linspace(0, 1, 6), include_lowest=True)
    print(pd.DataFrame({"predicted_ok": probabilities[:, 1], "actual_ok": observed[:, 1]})
          .groupby(bins, observed=True).agg({"predicted_ok": ["size", "mean"], "actual_ok": "mean"}))


def winter_check(model, train, candidates):
    scenario = pd.DataFrame([dict(temperature=-5, wind_chill=weather.wind_chill(-5, 10),
                                  wind_speed=10, duration=2400, stopped_time=0, x_pace=12,
                                  ghi_start=0, ghi_middle=0, ghi_end=0, is_race=False)])
    eligible = a.valid_outfits(candidates, False)
    ranked = predict.recommend_best(scenario, model, candidates, top_k=None, percentages=False)
    cold = train.loc[train["temperature"].between(-7, -3) & ~train["is_race"], "equipment"]
    counts = cold.value_counts()
    names = {a.outfit_to_string(row, True): a.outfit_to_string(row) for row in eligible}
    ranked["worn_near_minus_5"] = ranked["outfit"].map(
        lambda name: counts.get(tuple(sorted(names[name].split(", "))), 0))
    ranked.index += 1
    print(ranked.rename(columns={"Δ": "difference"}).to_string())


def main():
    train, validation, test, columns, candidates = prepare_blocks()
    features = [*a.INPUT_COLUMNS, *columns]
    for block in (train, validation, test):
        print(len(block), block.date_time_utc.min(), block.date_time_utc.max())
    fit = augmented(train, columns, candidates)
    mixed = augmented(validation, columns, candidates)
    base = lgb.LGBMClassifier(n_estimators=316, num_leaves=31, reg_alpha=.01, reg_lambda=.01,
                              verbose=-1, class_weight="balanced", importance_type="gain", n_jobs=4)
    weights = weight_dates(fit["date_time"]).to_numpy() * np.where(fit.is_augmented, .5, 1)
    base.fit(fit[features], fit.comfort_int, sample_weight=weights)
    for name, rows in (("mixed", mixed), ("recorded", mixed.loc[~mixed.is_augmented])):
        print(name, len(rows))
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        model.fit(rows[features], rows.comfort_int, sample_weight=np.where(rows.is_augmented, .5, 1))
        evaluate(model, test, features)
        winter_check(model, train, candidates)


if __name__ == "__main__":
    main()
