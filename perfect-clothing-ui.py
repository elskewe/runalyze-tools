from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from tzlocal import get_localzone

from perfect_clothing import assumptions, predict, weather

MODEL, CANDIDATE_OUTFITS = predict.load_data()
ALTERNATIVE_MODEL, _ = predict.load_data(assumptions.ALTERNATIVE_MODEL_FILENAME)


def filter_compression_socks(data: pd.DataFrame, include_compression_socks: bool) -> pd.DataFrame:
    """Removes outfits with compression socks from the data if `include_compression_socks` is False."""
    if not include_compression_socks:
        return data[~data["outfit"].str.contains(assumptions.CLOTHING_ABBREVIATIONS["Kompressionsstrümpfe"])]
    return data

def format_pace(pace_min_km: float):
    return f"{int(pace_min_km)}:{round(pace_min_km*60%60):02d} min/km"

@lru_cache
def predict_outfit(temperature: float, wind_speed_: float, cloud_cover_perc: float, duration_min: float,
                   stopped_time_min: float, pace_min_km: float, variability_index_pace_: float, date_: datetime,
                   is_race: bool, include_compression_socks: bool, latitude_: float, longitude_: float,
                   average_temperature: bool = False):
    temperatures = [temperature - 1, temperature, temperature + 1] if average_temperature else [temperature]
    radiation_df = pd.DataFrame({
        "date_time": date_,
        "elapsed_time": [(duration_min + stopped_time_min) * 60],
        "cloud_cover": cloud_cover_perc,
        "latitude": latitude_,
        "longitude": longitude_
    })
    ghi = radiation_df.groupby(["latitude", "longitude"], group_keys=False).apply(
        weather.get_radiation_data, include_groups=False
    )
    x_pace_min_km = pace_min_km/variability_index_pace_
    # Build your feature row from inputs
    features = ghi.iloc[[0] * len(temperatures)].reset_index(drop=True).assign(
        temperature=temperatures,
        wind_chill=[weather.wind_chill(temp, wind_speed_) for temp in temperatures],
        wind_speed=wind_speed_,  # is already in km/h in Runalyze data
        duration=duration_min * 60,
        stopped_time=stopped_time_min * 60,
        x_pace=60 / x_pace_min_km,
        pace=60 / pace_min_km,
        variability_index_pace=variability_index_pace_,
        is_race=is_race,
    )
    print(features)
    tables = []
    for model in (MODEL, ALTERNATIVE_MODEL):
        top = predict.recommend_best(features, model, CANDIDATE_OUTFITS, top_k=100)
        df = filter_compression_socks(top, include_compression_socks)
        df = df.rename(columns={"zuHeiss": "zh"})
        df["zh"] = df["zh"].map({True: "🔥", False: ""})
        tables.append(df)
    return (*tables, format_pace(pace_min_km), format_pace(x_pace_min_km),
            weather.ghi_mean(ghi.iloc[0]))


with gr.Blocks(fill_width=True) as demo:
    with gr.Row():
        with gr.Column(scale=2):
            temp = gr.Slider(-10, 35, step=1, value=15, label="Temperature (°C)")
            average_temperature = gr.Checkbox(label="Average predictions over ±1 °C")
            wind_speed = gr.Slider(0, 30, step=1, value=0, label="Wind speed (km/h)")
            cloud_cover = gr.Slider(0, 100, step=10, value=50, label="Cloud cover (%)")
            with gr.Row():
                pace = gr.Slider(2.5, 10, step=1/60, value=4.5, label="Pace (min/km)", scale=6)
                variability_index_pace = gr.Slider(1, 2, step=0.005, label="Variability index", visible=False)
                pace_display = gr.Textbox(label="pace", min_width=120, visible=False)
                x_pace_display = gr.Textbox(label="x_pace", min_width=120)
            duration = gr.Slider(0, 100, step=2.5, value=30, label="Duration (min)")
            stopped_time = gr.Slider(0, 15, step=1, value=0, label="Stopped time (min)")
            with gr.Row():
                date = gr.DateTime(label="Date", value=datetime.now(),
                                   # the timezone should be set automatically to the local timezone
                                   # when no value is passed, but this doesn't work unfortunately
                                   timezone=get_localzone().key, type="datetime", scale=2, min_width=200)
                with gr.Column(min_width=80):
                    race = gr.Checkbox(label="Race")
                    compression_socks = gr.Checkbox(label="Compression socks")
                ghi = gr.Number(label="GHI (W/m^2)", min_width=100)
            with gr.Row():
                latitude = gr.Number(label="Latitude", value=47.7664456, min_width=100)
                longitude = gr.Number(label="Longitude", value=9.1605106, min_width=100)
                current_location = gr.Button("", icon=Path(__file__).parent / "perfect_clothing" / "my-location.svg",
                                             size="lg", scale=0, min_width=56)
            location_status = gr.Markdown(visible=False)
        with gr.Column(scale=7):
            output_df = gr.DataFrame(show_row_numbers=True)
            output_df_alternative = gr.DataFrame(show_row_numbers=True)

    inputs = [temp, wind_speed, cloud_cover, duration, stopped_time, pace, variability_index_pace, date, race,
              compression_socks, latitude, longitude, average_temperature]
    change_args = {"fn": predict_outfit, "inputs": inputs,
                   "outputs": [output_df, output_df_alternative, pace_display, x_pace_display, ghi]}
    for i in inputs:
        i.change(**change_args)

    current_location.click(
        fn=None,
        inputs=[latitude, longitude],
        outputs=[latitude, longitude, location_status],
        js="""async (latitude, longitude) => {
            if (!navigator.geolocation) {
                return [latitude, longitude, {__type__: "update", visible: true,
                    value: "Location is unavailable. Use HTTPS or localhost and enter coordinates manually."}];
            }
            try {
                const position = await new Promise((resolve, reject) =>
                    navigator.geolocation.getCurrentPosition(resolve, reject, {timeout: 15000})
                );
                return [position.coords.latitude, position.coords.longitude, {__type__: "update", visible: false}];
            } catch (error) {
                const message = error.code === 1 ? "Location permission denied." :
                                error.code === 2 ? "Location unavailable." :
                                error.code === 3 ? "Location request timed out." :
                                "Could not retrieve location.";
                return [latitude, longitude, {__type__: "update", visible: true,
                    value: message + " You can enter coordinates manually."}];
            }
        }""",
    )

demo.launch()
