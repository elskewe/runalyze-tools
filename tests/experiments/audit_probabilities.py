"""Run with python -m tests.experiments.audit_probabilities from the project root."""

import numpy as np
import pandas as pd

from perfect_clothing import assumptions, predict, weather


def report(probabilities: np.ndarray, axis: int, step: float) -> None:
    changes = np.abs(np.diff(probabilities, axis=axis)) * 100
    largest = changes.max(axis=2)
    percentile = np.percentile(largest, 99)
    slider = ("duration", "stopped time")[axis]
    print(f"{slider} ({step:g} min), {largest.size} steps, p99 {percentile:.6f} pp, "
          f"max {largest.max():.6f} pp")
    print("duration, stopped time (min) | before -> after (%) | absolute changes (pp), cold/ok/warm")
    examples = {(11, 0)} if axis == 0 else {(16, 4), (16, 9)}
    for i, j in np.ndindex(largest.shape):
        if largest[i, j] < percentile and (i, j) not in examples:
            continue
        end = (i + 1, j) if axis == 0 else (i, j + 1)
        print(f"({i*2.5:g}, {j}) -> ({end[0]*2.5:g}, {end[1]}) | "
              f"{probabilities[i, j]*100} -> {probabilities[end]*100} | {changes[i, j]}")


def audit_model(filename: str) -> None:
    model, candidates = predict.load_data(filename)
    outfit = "Kurze Hose, Langarmshirt, T-Shirt, Skihandschuhe, Schal"
    encoding = next(row for row in assumptions.valid_outfits(candidates, False)
                    if assumptions.outfit_to_string(row) == outfit)
    print(f"{filename} | {outfit} | 5 °C, 20 km/h, 5:00 min/km, zero radiation, no race")
    features = pd.DataFrame({
        "duration": np.repeat(np.arange(0, 6001, 150), 16),
        "stopped_time": np.tile(np.arange(0, 901, 60), 41),
        "temperature": 5, "wind_chill": weather.wind_chill(5, 20), "wind_speed": 20,
        "x_pace": 12, "ghi_start": 0, "ghi_middle": 0, "ghi_end": 0, "is_race": False,
    })
    inputs = features.assign(**encoding)[model.feature_names_in_]
    probabilities = model.predict_proba(inputs).reshape(41, 16, 3)
    report(probabilities, 0, 2.5)
    report(probabilities, 1, 1)


if __name__ == "__main__":
    audit_model(assumptions.MODEL_FILENAME)
    audit_model(assumptions.ALTERNATIVE_MODEL_FILENAME)
