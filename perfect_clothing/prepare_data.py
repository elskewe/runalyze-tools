"""Prepares the data starting from the json data to a pandas dataframe with several fixes applied.

Furthermore, the clothing is encoded for use with ML.
"""

import json
from datetime import datetime
from typing import Any

import pandas as pd

from perfect_clothing import assumptions, weather
from runalyze import api


def prepare_data(data: list[api.ActivityType]) -> tuple[pd.DataFrame, list[str]]:
    """Prepares the data by converting the json data to a pandas dataframe.

    Also adds encoding for clothing layers etc. and returns the names of these new columns.
    """
    data_df = convert_to_df(data) # type: ignore
    data_df = remove_invalid_data(data_df)
    data_df = remove_unused_columns(data_df)
    # Recorded elapsed time can round down to one second less than moving time.
    data_df["elapsed_time"] = data_df["elapsed_time"].astype(float)
    shortfall = data_df["duration"] - data_df["elapsed_time"]
    rounded = (shortfall > 0) & (shortfall <= 1)
    data_df.loc[rounded, "elapsed_time"] = data_df.loc[rounded, "duration"]
    data_df = assumptions.calc_derived_columns(data_df)
    # recorded cloud cover is not reliable
    data_df["cloud_cover"] = data_df["weather_condition"].apply(assumptions.get_cloud_cover)
    data_df["wind_chill"] = data_df.apply(lambda row: weather.wind_chill(row["temperature"], row["wind_speed"]), axis=1)
    data_df[["ghi_start", "ghi_middle", "ghi_end"]] = data_df.groupby(
        # grouping by timezone is necessary to construct a pd.DatetimeIndex object
        ["latitude", "longitude", "timezone_offset"],
        sort=False, group_keys=False).apply(weather.get_radiation_data, include_groups=False)
    data_df = data_df.dropna(subset=assumptions.INPUT_COLUMNS.keys()) # type: ignore
    data_df, encoded_clothing_columns = encode_clothing_layers(data_df)
    data_df, encoded_clothing_columns = clean_data(data_df, encoded_clothing_columns)
    data_df["comfort_int"] = data_df["comfort"].map(assumptions.TEMPERATURE_LABEL_MAPPING)
    data_df["weather_condition_int"] = data_df["weather_condition"].map(assumptions.WEATHER_CONDITION_MAPPING.index)
    data_df["is_augmented"] = False
    data_df["note_sentiment"] = data_df.apply(assumptions.get_note_sentiment, axis=1)
    print("Created pandas df")
    return data_df, encoded_clothing_columns


def convert_to_df(data: list[dict[str, Any]]) -> pd.DataFrame:
    """Converts the json data to a pandas dataframe."""
    for e in data:
        e["sport"] = e["sport"]["name"]  # type: ignore
        if isinstance(t := e.get("type"), dict):
            e["type"] = t["name"]
        e["date_time"] = datetime.fromisoformat(e["date_time"])  # type: ignore
        e["location"], e["latitude"], e["longitude"] = (
            assumptions.get_location(e["date_time"], e.get("recurring_route")))  # type: ignore
        if isinstance(equipment := e.get("equipment"), list):
            e["equipment"] = assumptions.convert_equipment(equipment)  # type: ignore
            e |= assumptions.split_equipment(e["equipment"])
        e["is_race"] = bool(e.get("race_result"))

        tags = tuple(tag["tag"] for tag in e.get("tags", [])) if isinstance(e.get("tags"), list) else ()  # type: ignore
        e["tags"] = tags # type: ignore

        comfort_tags = [tag for tag in tags if tag in assumptions.VALID_COMFORT_TAGS]
        if len(comfort_tags) > 1:
            print(f"Activity {e['id']} has multiple comfort tags: {comfort_tags}.")
            # make this activity invalid as it is not clear which tag is correct
            e["equipment"] = None  # type: ignore
        e["comfort"] = comfort_tags[0] if comfort_tags else assumptions.OK_TEMPERATURE_LABEL

        if assumptions.TRACK_TAG in tags:
            e["is_track"] = True

    # try filling missing location data
    for i, e in enumerate(data):
        if e["latitude"] == 0 and e["longitude"] == 0:
            # use older data point (list starts with newest activities)
            e["latitude"] = data[i + 1]["latitude"]
            e["longitude"] = data[i + 1]["longitude"]
            if e["latitude"] == 0 and e["longitude"] == 0:
                # use newer data point as alternative
                e["latitude"] = data[i - 1]["latitude"]
                e["longitude"] = data[i - 1]["longitude"]

    return pd.DataFrame.from_records(data, index="id")


def remove_invalid_data(data: pd.DataFrame) -> pd.DataFrame:
    """Removes activities with missing data"""
    data = data[~data["weather_condition"].str.contains("unknown")]  # missing weather
    data = data.dropna(subset=["equipment"])  # without equipment data the activity is not usable
    # remove activities with invalid clothing items
    data = data[~data["equipment"].apply(lambda lst: any(e in assumptions.INVALID_CLOTHING for e in lst))]
    # remove activities without a value set for either lower body or upper body clothing
    data = data[(data["lower_body"].str.len() > 0) & (data["upper_body"].str.len() > 0)]
    # remove activities with race only clothing which are not races
    data = data[data["is_race"]
                | ~data["equipment"].apply(lambda lst: any(e in assumptions.CLOTHING_ONLY_FOR_RACES for e in lst))]
    return data  # noqa: RET504


def remove_unused_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Drops columns that are not required for the clothing prediction workflow."""
    return data.drop(columns=assumptions.UNUSED_COLUMNS, errors="ignore")


def clean_data(data: pd.DataFrame, encoded_clothing_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Cleans the data

    - relabels all "zuHeiss" instances to "zuWarmAngezogen" (zuHeiss is deterministic in UI only)
    - removes infrequent outfits except valid race outfits, configured item exceptions,
      and activities within the configured recency window
        - then removes clothing encoding columns which are now superfluous
    - removes unused columns
    """
    # Relabel all "zuHeiss" to "zuWarmAngezogen" since zuHeiss is determined deterministically in
    # the UI based on outfit feasibility, not predicted by the ML model
    data.loc[data["comfort"] == "zuHeiss", "comfort"] = "zuWarmAngezogen"

    # Remove data with outfits that only occur infrequently. An exception is made for combinations
    # which are valid for races (i.e. the have the necessary equipment from
    # `assumptions.NECESSARY_EQUIPMENT_FOR_RACES`) because otherwise there is too little data for
    # these outfits as well as items specified in
    # `assumptions.OUTFIT_FREQUENCY_THRESHOLD_EXCEPTIONS`. Also keep activities within the
    # configured recency window.
    e = data["equipment"]
    worn_counts = e.map(e.value_counts())
    last_worn = pd.to_datetime(data["date_time"], utc=True).groupby(e).transform("max")
    outfits = data[encoded_clothing_columns].to_dict(orient="records")
    available_for_non_races = pd.Series(
        [assumptions.outfit_is_available_for_non_races(count, outfit, last_date)
         for count, outfit, last_date in zip(worn_counts, outfits, last_worn)],
        index=data.index,
    )
    data = data[available_for_non_races
                | (data[encoded_clothing_columns].apply(
                    lambda r: assumptions.valid_outfits([r.to_dict()], True), axis=1)
                    # The return is either the (valid) outfit or an empty list. This truthy and
                    # can thus be converted to bool directly
                    .apply(bool))
                ]
    # remove clothing encoding columns which are now superfluous due to not having any outfits with
    # that many layers
    columns_to_remove = [c for c in encoded_clothing_columns if (data[c] == 0).all()]
    data = data.drop(columns=columns_to_remove)
    encoded_clothing_columns = [c for c in encoded_clothing_columns if c not in columns_to_remove]
    return data, encoded_clothing_columns


def encode_clothing_layers(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Encodes the clothing layers into ints for each category.

    Also returns the added column names."""
    new_columns = []
    for category, items in assumptions.SORTED_CLOTHING.items():
        n_layers = int(data[category].str.len().max())  # number of layers needed
        column_names = [f"{category}_layer{i}" for i in range(1, n_layers + 1)]
        new_columns.extend(column_names)
        # clothing sorted descending from warmer to less warm
        encoded_clothing = data[category].apply(lambda e: sorted(e, key=items.index, reverse=True)).apply(
            # encode clothing as layers, with 0 meaning nothing in this layer and a number mapping
            # to the 1-based index in `items`
            lambda clothes: [items.index(clothes[i])+1 if i < len(clothes) else 0 for i in range(n_layers)])
        data[column_names] = pd.DataFrame(encoded_clothing.to_list(), index=data.index)

    return data, new_columns

def candidate_outfits(data: pd.DataFrame, encoded_clothing_columns: list[str]) -> pd.DataFrame:
    """Compute outfit eligibility from the supplied recordings."""
    outfits_df = data.assign(date_time=pd.to_datetime(data["date_time"], utc=True)).groupby(
        encoded_clothing_columns, as_index=False, sort=False).agg(
        n_worn=("date_time", "size"),
        last_worn=("date_time", "max"),
    ).sort_values(by="n_worn", ascending=False)
    outfits_df["race_only"] = ~outfits_df.apply(
        lambda row: assumptions.outfit_is_available_for_non_races(
            row["n_worn"], row[encoded_clothing_columns].to_dict(), row["last_worn"]),
        axis=1,
    )
    outfits_df["last_worn"] = outfits_df["last_worn"].dt.strftime("%Y-%m-%d")
    return outfits_df


def save_candidate_outfits(data: pd.DataFrame, encoded_clothing_columns: list[str]) -> list[dict[str, int]]:
    """Saves the candidate outfits to a json file for later use."""
    outfits_df = candidate_outfits(data, encoded_clothing_columns)
    outfits = outfits_df.to_dict(orient="records")

    with open(assumptions.CANDIDATE_OUTFITS_FILENAME, "w", encoding="utf-8") as f:
        json.dump(outfits, f, indent=4)

    return outfits_df[encoded_clothing_columns + ["race_only"]].to_dict(orient="records")


def filter_close_activities(data_df: pd.DataFrame) -> pd.DataFrame:
    """Remove activities where the end time is less than MIN_ACTIVITY_TIME_GAP from the end of the previous activity.

    Filtering is based on non-augmented activities. Activities identified for removal are removed by ID,
    which also removes their synthetic variants. Keep a complete merge if any contributor survives.
    """
    non_augmented = data_df[~data_df['is_augmented']].sort_values('end_time_utc')
    ids_to_remove = set()
    prev_end = non_augmented['end_time_utc'].iloc[0] - 2*assumptions.MIN_ACTIVITY_TIME_GAP
    for idx, row in non_augmented.iterrows():
        if (row['end_time_utc'] - prev_end) < assumptions.MIN_ACTIVITY_TIME_GAP and not row["is_race"]:
            ids_to_remove.add(idx)
        prev_end = row['end_time_utc']
    keep = ~data_df.index.isin(ids_to_remove)
    if "source_ids" in data_df:
        merged = data_df["source_ids"].notna()
        keep[merged] = data_df.loc[merged, "source_ids"].map(lambda ids: not ids_to_remove.issuperset(ids))
    return data_df[keep]
