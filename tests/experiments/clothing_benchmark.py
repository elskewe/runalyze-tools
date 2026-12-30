"""Trains and evaluates models in memory without overwriting saved models or caches.

Run with python -B -m tests.experiments.clothing_benchmark.
"""

import json
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from perfect_clothing import assumptions as a, load_data, predict, prepare_data, train, weather
from tests.experiments.clothing_calibration import activity_sessions, recorded_only


START = "2025-08-09"
SEED = 42


def recordings(start=START):
    activities = load_data.get_data()
    dates = pd.Series([row["date_time"] for row in activities])
    times = pd.DataFrame({"date_time": dates, "elapsed_time": [row.get("elapsed_time") for row in activities]})
    sessions = activity_sessions(times)
    held_out = dates.str[:10].ge(start).groupby(sessions).transform("any")
    with open(a.GEOPY_CACHE, encoding="utf-8") as file:
        locations = json.load(file)

    def coordinates(name):
        return locations[name]["latitude"], locations[name]["longitude"]

    with patch.object(a, "lookup_location", coordinates):
        past, columns = prepare_data.prepare_data([r for r, keep in zip(activities, held_out) if not keep])
        with patch.object(prepare_data, "clean_data", recorded_only):
            later, later_columns = prepare_data.prepare_data([r for r, keep in zip(activities, held_out) if keep])
    # Evaluate only outfits that can be represented by the training feature schema.
    extra = list(set(later_columns) - set(columns))
    later = later.loc[~later[extra].ne(0).any(axis=1)].copy()
    for column in set(columns) - set(later_columns):
        later[column] = 0
    return past, later, columns


def compare(past, later, columns):
    features = [*a.INPUT_COLUMNS, *columns]
    catalog = prepare_data.candidate_outfits(past, columns)
    candidates = catalog.to_dict("records")
    counts = catalog.set_index(columns)["n_worn"]
    worn = counts.reindex(pd.MultiIndex.from_frame(later[columns]), fill_value=0).to_numpy()
    observed = later.comfort_int.to_numpy()
    rare = worn < a.OUTFIT_FREQUENCY_THRESHOLD
    print("Recorded test runs", len(later), "rare", rare.sum(), "unseen", (worn == 0).sum())
    print("Test labels", later.comfort_int.value_counts().to_dict())
    print("Rare labels", later.loc[rare, "comfort_int"].value_counts().to_dict())
    masks = {"all": np.ones(len(later), dtype=bool), "rare": rare, "common": ~rare}
    baseline = {}

    def evaluate(name, rows, cv, trees, leaves):
        x = rows[features]
        weights = train.weight_dates(rows.date_time).to_numpy() * np.where(rows.is_augmented, .5, 1)
        base = lgb.LGBMClassifier(n_estimators=trees, num_leaves=leaves, reg_alpha=.01, reg_lambda=.01,
                                  verbose=-1, class_weight="balanced", importance_type="gain", n_jobs=4)
        model = CalibratedClassifierCV(base, cv=cv, method="sigmoid")
        model.fit(x, rows.comfort_int, sample_weight=weights)
        probs = model.predict_proba(later[features])
        loss = -np.log(np.clip(probs[np.arange(len(later)), observed + 1], 1e-15, 1))
        brier = ((probs - (observed[:, None] == model.classes_))**2).sum(axis=1)
        if name == "committed":
            baseline[trees] = loss
        print(name, trees, flush=True)
        for label, mask in masks.items():
            diff = (loss - baseline[trees])[mask]
            print(label, "loss %.4f, Brier %.4f, P(ok) %.3f, observed %.3f, loss delta %+.4f" %
                  (loss[mask].mean(), brier[mask].mean(), probs[mask, 1].mean(), (observed[mask] == 0).mean(),
                   diff.mean()))
        # Compare recommendations using the same eligible catalog in all variants.
        eligible = a.valid_outfits(candidates, False)
        nonrace = later.loc[~later.is_race]
        ranked = np.array([predict.score_outfits(row.to_frame().T.infer_objects(), eligible, model)
                           for _, row in nonrace.iterrows()])
        scores = ranked[:, :, 1] - np.abs(ranked[:, :, 2] - ranked[:, :, 0])
        best = scores.argmax(axis=1)
        rare_options = np.array([outfit["n_worn"] < a.OUTFIT_FREQUENCY_THRESHOLD for outfit in eligible])
        print("Rare top choices", rare_options[best].sum(), "of", len(best))
        winter = pd.DataFrame([dict(temperature=-5, wind_chill=weather.wind_chill(-5, 10),
                                    wind_speed=10, duration=2400, stopped_time=0, x_pace=12,
                                    ghi_start=0, ghi_middle=0, ghi_end=0, is_race=False)])
        top = predict.recommend_best(winter, model, candidates, top_k=1, percentages=False).iloc[0]
        print("Winter top", top.outfit, top.n, round(top["P(ok)"], 3), flush=True)

    # Reproduce the committed augmentation and ID-based filtering on the historical block.
    rows = train.augment_data(past, columns, candidates).drop(columns="source_ids", errors="ignore")
    rows = prepare_data.filter_close_activities(rows).drop_duplicates(features)
    models = [(100, 17), (316, 31)]
    for trees, leaves in models:
        groups = rows.index if trees == 100 else np.arange(len(rows))
        cv = list(StratifiedGroupKFold(shuffle=True, random_state=SEED).split(rows, rows.comfort_int, groups))
        evaluate("committed", rows, cv, trees, leaves)

    # Keep the outer test block fixed and give both alternatives identical inner folds.
    splits = list(StratifiedGroupKFold(shuffle=True, random_state=SEED).split(past, past.comfort_int,
                                                                            activity_sessions(past)))
    for name in ("shared", "per-fold"):
        blocks, cv = [], []
        offset = 0
        for fit_idx, cal_idx in splits:
            fit = past.iloc[fit_idx]
            options = candidates if name == "shared" else prepare_data.candidate_outfits(fit, columns).to_dict("records")
            fit = train.augment_data(fit, columns, options)
            cal = train.augment_data(past.iloc[cal_idx], columns, options, include_merges=False)
            fit = prepare_data.filter_close_activities(fit).drop_duplicates(features)
            cal = prepare_data.filter_close_activities(cal).drop_duplicates(features)
            blocks.extend([fit, cal])
            boundary = offset + len(fit)
            end = boundary + len(cal)
            cv.append((np.arange(offset, boundary), np.arange(boundary, end)))
            offset = end
        rows = pd.concat(blocks, ignore_index=True)
        for trees, leaves in models:
            evaluate(name, rows, cv, trees, leaves)


@contextmanager
def cached_radiation():
    # Memoize identical radiation calls across repeated augmentation of the same recording.
    radiation = weather.get_radiation

    @lru_cache(maxsize=None)
    def cached(lat, lon, dates, cover):
        return radiation(lat, lon, pd.DatetimeIndex(dates), np.asarray(cover))

    def get_radiation(lat, lon, dates, cover):
        return cached(lat, lon, tuple(dates), tuple(cover)) if len(dates) == 3 else radiation(lat, lon, dates, cover)

    with patch.object(weather, "get_radiation", get_radiation):
        yield


def main():
    with cached_radiation():
        compare(*recordings())


if __name__ == "__main__":
    main()
