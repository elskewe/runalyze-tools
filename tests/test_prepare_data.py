import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1]))

import pandas as pd
import pytest

from perfect_clothing import assumptions
from perfect_clothing.prepare_data import clean_data, filter_close_activities, save_candidate_outfits
from tests.experiments.clothing_calibration import activity_sessions


def test_close_activities_keep_merge_if_any_contributor_survives():
    data = pd.DataFrame({
        "end_time_utc": pd.date_range("2026-01-01", periods=6, freq="5min", tz="UTC"),
        "is_race": False,
        "is_augmented": [False, False, False, True, True, True],
        "source_ids": [None, None, None, None, (1, 2), (2, 3)],
    }, index=[1, 2, 3, 2, 2, 3])
    kept = filter_close_activities(data)
    assert kept.index.tolist() == [1, 2]
    assert kept["source_ids"].dropna().tolist() == [(1, 2)]
    assert filter_close_activities(data.drop(columns="source_ids")).index.tolist() == [1]


def test_activity_sessions_use_running_end_and_ignore_comfort():
    start = pd.Timestamp("2026-01-01", tz="UTC")
    data = pd.DataFrame({
        "date_time": start + pd.to_timedelta([75, 0, 5, 96], unit="min"),
        "elapsed_time": [300, 3600, 300, 240],
        "comfort_int": [1, 0, -1, 0],
    }, index=[4, 1, 2, 5])
    assert activity_sessions(data).to_dict() == {4: 0, 1: 0, 2: 0, 5: 1}
    assert activity_sessions(data.drop(index=1)).to_dict() == {4: 1, 2: 0, 5: 2}


@pytest.mark.parametrize(
    "names, expected",
    [
        (["Langarmshirt", "2. Langarmshirt"], ("Langarmshirt", "Langarmshirt")),
        (["Unterziehshirt mit kurzen Ärmeln", "Schuhe"], ("T-Shirt",)),
    ],
)
def test_convert_equipment_keeps_aliases(names, expected):
    assert assumptions.convert_equipment([{"name": name} for name in names]) == expected


def test_valid_outfits_ignores_empty_layers(monkeypatch):
    items = assumptions.SORTED_CLOTHING["upper_body"]
    monkeypatch.setattr(assumptions, "CLOTHING_ONLY_FOR_RACES", [items[-1]])
    monkeypatch.setitem(assumptions.NECESSARY_RACE_CLOTHING, "upper_body", [items[-1]])

    empty = {"upper_body_layer1": 0}
    worn = {"upper_body_layer1": len(items)}
    assert assumptions.valid_outfits([empty, worn], False) == [empty]
    assert assumptions.valid_outfits([empty, worn], True) == [worn]


@pytest.mark.parametrize(
    "recency_years, expected_ids",
    [
        (3, [1]),
        (1, []),
    ],
)
def test_clean_data_keeps_recent_infrequent_outfits(monkeypatch, recency_years, expected_ids):
    now = pd.Timestamp.now(tz="UTC")
    data = pd.DataFrame(
        {
            "equipment": [("outfit 1",), ("outfit 2",)],
            "date_time": [
                now - pd.DateOffset(years=2),
                now - pd.DateOffset(years=4),
            ],
            "comfort": ["ok", "ok"],
            "upper_body_layer1": [1, 1],
            "lower_body_layer1": [1, 1],
        },
        index=[1, 2],
    )
    monkeypatch.setattr(assumptions, "OUTFIT_FREQUENCY_THRESHOLD", 2)
    monkeypatch.setattr(assumptions, "OUTFIT_FREQUENCY_THRESHOLD_EXCEPTIONS", [])
    monkeypatch.setattr(assumptions, "OUTFIT_RECENCY_THRESHOLD_YEARS", recency_years)
    monkeypatch.setattr(assumptions, "valid_outfits", lambda outfits, is_race: [])

    cleaned, _ = clean_data(data, ["upper_body_layer1", "lower_body_layer1"])

    assert cleaned.index.tolist() == expected_ids


def test_save_candidate_outfits_uses_shared_frequency_exceptions(monkeypatch, tmp_path):
    now = pd.Timestamp.now(tz="UTC")
    encoded_columns = ["upper_body_layer1", "lower_body_layer1", "legs_layer1"]
    data = pd.DataFrame(
        {
            "equipment": [
                ("Kompressionsstrümpfe",),
                ("Kompressionsstrümpfe",),
                (),
            ],
            "date_time": [
                now - pd.DateOffset(years=2),
                now - pd.DateOffset(years=4),
                now - pd.DateOffset(years=4),
            ],
            "upper_body_layer1": [1, 2, 3],
            "lower_body_layer1": [1, 1, 1],
            "legs_layer1": [0, 0, 1],
        }
    )
    monkeypatch.setattr(assumptions, "OUTFIT_FREQUENCY_THRESHOLD", 2)
    monkeypatch.setattr(assumptions, "OUTFIT_FREQUENCY_THRESHOLD_EXCEPTIONS", ["Kompressionsstrümpfe"])
    monkeypatch.setattr(assumptions, "OUTFIT_RECENCY_THRESHOLD_YEARS", 3)
    monkeypatch.setattr(assumptions, "CANDIDATE_OUTFITS_FILENAME", str(tmp_path / "outfits.json"))

    save_candidate_outfits(data, encoded_columns)
    with open(assumptions.CANDIDATE_OUTFITS_FILENAME, encoding="utf-8") as f:
        outfits = json.load(f)

    assert [outfit["race_only"] for outfit in outfits] == [False, True, False]
    assert [outfit["n_worn"] for outfit in outfits] == [1, 1, 1]
