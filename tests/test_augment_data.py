import sys
from pathlib import Path

# tests live in a sibling directory of the package; ensure the parent of this file is on
# the import path so that `perfect_clothing` can be imported.
sys.path.append(str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from perfect_clothing import assumptions, augment_data


def make_base_row():
    # minimal set of features used by generate_new_features plus a few extras
    return pd.Series({
        "ghi_start": 100,
        "ghi_middle": 100,
        "ghi_end": 100,
        "cloud_cover": 100,
        "latitude": 0,
        "longitude": 0,
        "date_time": pd.Timestamp("2020-01-01 12:00"),
        "elapsed_time": 3600,
        "comfort_int": 0,
        "note_sentiment": 1,
        "wind_speed": 0,
        "temperature": 20,
        "variability_index_pace": 1,
        "x_pace": 0,
        "stopped_time": 0,
        "pace": 0,
        "is_race": False,
        "upper_body_layer1": 1,
        "lower_body_layer1": 1,
    })


@pytest.mark.parametrize("sentiments, expected", [
    ([-1, 0, 1], None),
    ([-1, 0, -1], -1),
    ([0, 0, 0], 0),
])
def test_merged_activity_sentiment(sentiments, expected):
    rows = pd.DataFrame({
        "date_time": pd.date_range("2026-01-01", periods=3, freq="20min", tz="UTC"),
        "duration": 1200,
        "elapsed_time": 1200,
        "distance": 3,
        "x_pace": 10,
        "temperature": 5,
        "wind_speed": 5,
        "cloud_cover": 0,
        "latitude": 0,
        "longitude": 0,
        "sport": "running",
        "comfort_int": 0,
        "is_race": False,
        "timezone_offset": 0,
        "weather_condition": "sunny",
        "upper_body_layer1": 1,
        "note_sentiment": sentiments,
        "note": ["first", "middle", "last"],
    })
    rows = assumptions.calc_derived_columns(rows)
    merges = augment_data.generate_merged_activities(rows, ["upper_body_layer1"])
    assert rows["note_sentiment"].tolist() == sentiments
    assert rows["note"].tolist() == ["first", "middle", "last"]
    if expected is None:
        assert merges == []
        return
    merged, = merges
    assert merged["source_ids"] == (0, 1, 2)
    assert merged["note_sentiment"] == expected
    assert merged["note"] == "first\n\nmiddle\n\nlast"


def test_merged_activity_retains_every_source_id():
    rows = pd.DataFrame({
        "date_time": pd.date_range("2026-01-01", periods=2, freq="20min", tz="UTC"),
        "duration": [1200, 1800],
        "elapsed_time": [1200, 1800],
        "distance": [3, 4.5],
        "x_pace": 10,
        "temperature": 5,
        "wind_speed": 5,
        "cloud_cover": 0,
        "latitude": 0,
        "longitude": 0,
    }, index=[8, 2])
    merged = augment_data.merge_activities(rows, [])
    assert merged.name == 2
    assert merged["source_ids"] == (8, 2)
    assert merged["duration"] == 3000


@pytest.mark.parametrize("label, stops, seed, fixed_time, expected", [
    (-1, 0, 3, 600, np.random.default_rng(3).uniform(450, 750)),
    (1, 610, 3, 10, None),
    (1, 590, 21, None, 590 - 600 + np.random.default_rng(21).uniform(-150, 150)),
])
def test_centered_stops_check_sampled_time(monkeypatch, label, stops, seed, fixed_time, expected):
    row = make_base_row()
    row["date_time"] = pd.Timestamp("2020-03-20 18:20+01:00")
    row["duration"] = 2400
    row["distance"] = 8
    row["stopped_time"] = stops
    row["comfort_int"] = label
    row["comfort"] = assumptions.REVERSE_TEMPERATURE_LABEL_MAPPING[label]
    row["note_sentiment"] = 0
    monkeypatch.setattr(assumptions, "INPUT_COLUMNS", {"stopped_time": -300})
    columns = ["upper_body_layer1", "lower_body_layer1"]
    row["upper_body_layer1"] = 3
    fixed = augment_data.generate_new_features(1, row, 0, columns, 2)
    sampled = augment_data.generate_new_features(1, row, 0, columns, 2, stop_rng=np.random.default_rng(seed))
    assert [r["stopped_time"] for r in fixed] == ([] if fixed_time is None else [fixed_time])
    if expected is None:
        assert not sampled
        return
    generated, = sampled
    assert generated["stopped_time"] == pytest.approx(expected)
    for key in ("id", "comfort", "comfort_int", "duration", "distance"):
        assert generated[key] == (1 if key == "id" else row[key])
    elapsed = 2400 + expected
    assert generated["elapsed_time"] == pytest.approx(elapsed)
    assert generated["end_time_utc"] == row["date_time"].tz_convert("UTC") + pd.to_timedelta(elapsed, unit="s")
    ghi = augment_data.weather.radiation_features(row["date_time"], elapsed, 100, 0, 0)
    assert {k: generated[k] for k in ghi} == pytest.approx(ghi.iloc[0].to_dict())


def test_duration_and_stopped_time_across_sunset(monkeypatch):
    row = make_base_row()
    row["date_time"] = pd.Timestamp("2020-03-20 18:20+01:00")
    row["cloud_cover"] = 0
    row["duration"] = 2400
    row["elapsed_time"] = 2400.4
    row["distance"] = 8
    row["pace"] = row["x_pace"] = 12
    row["comfort_int"] = -1
    row["note_sentiment"] = 0
    monkeypatch.setattr(assumptions, "INPUT_COLUMNS", {"stopped_time": -300})
    shorter, longer = sorted(augment_data.generate_new_duration(1, row), key=lambda r: r["duration"])
    stopped, = augment_data.generate_new_features(1, row, 0, [], 2)

    for generated, duration, stop in [(shorter, 36, 0), (longer, 44, 0), (stopped, 40, 10)]:
        assert generated["duration"] == pytest.approx(duration * 60)
        assert generated["stopped_time"] == stop * 60
        assert generated["distance"] == pytest.approx(duration / 5)
        assert generated["pace"] == generated["x_pace"] == 12
        elapsed = (duration + stop) * 60
        assert generated["elapsed_time"] == pytest.approx(elapsed, abs=1)
        assert generated["end_time_utc"] == row["date_time"].tz_convert("UTC") + pd.Timedelta(seconds=elapsed)
        ui_ghi = augment_data.weather.radiation_features(row["date_time"], elapsed, 0, 0, 0)
        assert {k: generated[k] for k in ui_ghi} == pytest.approx(ui_ghi.iloc[0].to_dict())
    assert shorter["ghi_middle"] + shorter["ghi_end"] > 0
    assert stopped["ghi_middle"] + stopped["ghi_end"] == pytest.approx(0)


def _run_with_delta(monkeypatch, delta, threshold):
    """Helper: monkeypatches radiation to add `delta` to each GHI component and runs
    `generate_new_features`. Returns the produced rows.
    """
    monkeypatch.setattr(assumptions, "INPUT_COLUMNS", {"ghi_start": 1, "ghi_middle": 1, "ghi_end": 1})
    monkeypatch.setattr(assumptions, "GHI_AUGMENTATION_THRESHOLD", threshold)

    def fake_rad(df, include_groups=False):
        return pd.DataFrame({
            "ghi_start": df["ghi_start"] + delta,
            "ghi_middle": df["ghi_middle"] + delta,
            "ghi_end": df["ghi_end"] + delta,
        }, index=df.index)

    monkeypatch.setattr(augment_data.weather, "get_radiation_data", fake_rad)

    return augment_data.generate_new_features(
        id_=0,
        base_row=make_base_row(),
        encoded_clothing_columns=["upper_body_layer1", "lower_body_layer1"],
        most_frequent_comfort_label=1,
        augmentation_factor=2,
    )


@pytest.mark.parametrize("delta,threshold,expect_any", [
    (1, 5, False),  # small change -> suppressed
    (10, 5, True),  # larger change -> kept
])
def test_ghi_augmentation_delta(monkeypatch, delta, threshold, expect_any):
    rows = _run_with_delta(monkeypatch, delta, threshold)
    if expect_any:
        assert rows, "augmentation should occur when avg change > threshold"
    else:
        assert rows == [], "augmentation should be suppressed when avg change <= threshold"


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("sentiment,changes,expected", [
    (1, (10, 0, 10), True),
    (1, (10, 5, -1), False),
    (-1, (-10, -5, -1), True),
    (-1, (-10, 1, -5), False),
    (-1, (0, 0, 0), False),  # the first two readings are dark and the last is unchanged
])
def test_solar_direction(monkeypatch, factor, sentiment, changes, expected):
    monkeypatch.setattr(assumptions, "INPUT_COLUMNS", {"ghi_end": 1})
    row = make_base_row()
    monkeypatch.setattr(assumptions, "can_outfit_be_zuHeiss", lambda outfit, is_race: False)
    row["comfort_int"] = sentiment
    row["note_sentiment"] = sentiment
    row["date_time"] = pd.Timestamp("2020-01-01 11:00" if sentiment > 0 else "2020-01-01 06:00")
    row["ghi_start"], row["ghi_middle"], row["ghi_end"] = (-10, 10, 10) if sentiment > 0 else (0, 0, 10)

    def fake_rad(df):
        start, middle, end = augment_data.weather.ghi_raw(row) + changes
        return pd.DataFrame({"ghi_start": start - middle, "ghi_middle": middle,
                             "ghi_end": end - middle}, index=df.index)

    monkeypatch.setattr(augment_data.weather, "get_radiation_data", fake_rad)
    rows = augment_data.generate_new_features(0, row, 0, [], factor)
    assert bool(rows) == expected
