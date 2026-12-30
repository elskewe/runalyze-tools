"""Compare outfit rankings with python -m tests.experiments.forecast_experiment."""

import argparse

import numpy as np
import pandas as pd

from perfect_clothing import assumptions, predict, weather


def compare_forecasts(model, candidates, forecasts, *, start, latitude, longitude,
                      duration_min, stopped_min, pace_min_km, is_race=False):
    """Use the first forecast as baseline and weight all scenarios equally."""
    if len(forecasts) < 2:
        raise ValueError("Provide at least two forecasts")
    scenarios = pd.DataFrame(forecasts, columns=["temperature", "wind_speed", "cloud_cover"])
    if (not np.isfinite(scenarios).all().all() or (scenarios.wind_speed < 0).any()
            or not scenarios.cloud_cover.between(0, 100).all()):
        raise ValueError("Use finite forecasts with nonnegative wind and cloud cover from 0 to 100")

    scenarios["wind_chill"] = [weather.wind_chill(t, w) for t, w, _ in forecasts]
    scenarios["date_time"] = start
    scenarios["elapsed_time"] = (duration_min + stopped_min) * 60
    scenarios["latitude"] = latitude
    scenarios["longitude"] = longitude
    radiation = scenarios.groupby(["latitude", "longitude"], group_keys=False).apply(
        weather.get_radiation_data, include_groups=False
    )
    features = scenarios.join(radiation).assign(
        duration=duration_min * 60, stopped_time=stopped_min * 60,
        x_pace=60 / pace_min_km, is_race=is_race,
    )
    outfits = assumptions.valid_outfits(candidates, is_race)
    if not outfits:
        raise ValueError("No eligible outfits")
    probabilities = np.stack([
        predict.score_outfits(features.iloc[[i]], outfits, model)
        for i in range(len(features))
    ])
    rankings = [predict.rank_outfits(outfits, p, is_race) for p in probabilities]
    average = predict.rank_outfits(outfits, probabilities.mean(axis=0), is_race)
    return features, rankings, average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", action="append", nargs=3, type=float,
                        metavar=("C", "KM/H", "CLOUD_PERCENT"),
                        help="Repeat for each scenario, baseline first")
    parser.add_argument("--model", default=assumptions.MODEL_FILENAME)
    parser.add_argument("--race", action="store_true")
    args = parser.parse_args()
    forecasts = args.forecast or [(6, 15, 50), (5, 20, 80), (7, 10, 20)]
    if len(forecasts) < 2:
        parser.error("Repeat --forecast at least twice")
    model, candidates = predict.load_data(args.model)
    features, rankings, average = compare_forecasts(
        model, candidates, forecasts, start=pd.Timestamp("2026-03-15 12:00", tz="Europe/Berlin"),
        latitude=47.7664456, longitude=9.1605106, duration_min=40, stopped_min=0,
        pace_min_km=5, is_race=args.race,
    )
    print("15 March 2026, noon in Europe/Berlin, 40 min at 5 min/km, no stops")
    print(features[["temperature", "wind_speed", "cloud_cover", "wind_chill",
                    "ghi_start", "ghi_middle", "ghi_end"]].round(2).to_string())
    winners = pd.DataFrame([ranking.iloc[0] for ranking in [*rankings, average]])
    winners.index = ["baseline", *range(1, len(rankings)), "mean"]
    print(winners[["outfit", "P(kalt)", "P(ok)", "P(warm)"]].round(4).to_string())
    preferred = winners["outfit"].iloc[:-1]
    for label in ["baseline", "mean"]:
        matches = preferred.eq(winners.loc[label, "outfit"]).sum()
        print(f"{label} winner ranked first in {matches}/{len(rankings)} scenarios")


if __name__ == "__main__":
    main()
