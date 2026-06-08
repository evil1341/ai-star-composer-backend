from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import os
import re
import math
import joblib
import requests
import numpy as np
import soundfile as sf

from datetime import datetime, timedelta
from scipy.signal import butter, lfilter


app = FastAPI()

os.makedirs("generated_sounds", exist_ok=True)
app.mount("/sounds", StaticFiles(directory="generated_sounds"), name="sounds")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


PLANET_CODES = {
    "Mercury": "199",
    "Venus": "299",
    "Earth": "399",
    "Mars": "499",
    "Jupiter": "599",
    "Saturn": "699",
    "Uranus": "799",
    "Neptune": "899",
    "Moon": "301",
}

PLANET_IDS = {
    "Mercury": 1,
    "Venus": 2,
    "Earth": 3,
    "Mars": 4,
    "Jupiter": 5,
    "Saturn": 6,
    "Uranus": 7,
    "Neptune": 8,
    "Moon": 10,
}

MODEL_PATH = "offline_planet_xgboost_model.pkl"

model_package = joblib.load(MODEL_PATH)
offline_model = model_package["model"]


def get_date_range(date: str = None):
    if date:
        stop_date = datetime.strptime(date, "%Y-%m-%d")
    else:
        stop_date = datetime.now()

    start_date = stop_date - timedelta(days=1)

    return (
        start_date.strftime("%Y-%m-%d"),
        stop_date.strftime("%Y-%m-%d"),
    )


@app.get("/")
def root():
    return {
        "status": "running",
        "message": "AI Star Composer API is running",
    }


@app.get("/planet-data")
def get_planet_data(planet: str, date: str = None):
    if planet not in PLANET_CODES:
        return {"error": "Unknown planet"}

    code = PLANET_CODES[planet]
    start_time, stop_time = get_date_range(date)

    url = (
        "https://ssd.jpl.nasa.gov/api/horizons.api"
        f"?format=json"
        f"&COMMAND='{code}'"
        f"&CENTER='500@10'"
        f"&EPHEM_TYPE='VECTORS'"
        f"&START_TIME='{start_time}'"
        f"&STOP_TIME='{stop_time}'"
        f"&STEP_SIZE='1d'"
    )

    try:
        response = requests.get(url, timeout=12)
    except requests.RequestException:
        return {"error": "NASA request failed"}

    if response.status_code != 200:
        return {"error": "NASA API failed"}

    data = response.json()
    text = data.get("result", "")

    pattern = re.search(
        r"X =\s*([-\d.E+]+)\s*Y =\s*([-\d.E+]+)\s*Z =\s*([-\d.E+]+).*?"
        r"VX=\s*([-\d.E+]+)\s*VY=\s*([-\d.E+]+)\s*VZ=\s*([-\d.E+]+)",
        text,
        re.DOTALL,
    )

    if not pattern:
        return {"error": "Parse failed"}

    x = float(pattern.group(1))
    y = float(pattern.group(2))
    z = float(pattern.group(3))

    vx = float(pattern.group(4))
    vy = float(pattern.group(5))
    vz = float(pattern.group(6))

    distance = math.sqrt(x * x + y * y + z * z)
    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    angle = math.degrees(math.atan2(y, x))

    return {
        "planet": planet,
        "start_time": start_time,
        "stop_time": stop_time,
        "distance_km": round(distance, 2),
        "speed_km_s": round(speed, 2),
        "angle_deg": round(angle, 2),
        "mode": "ONLINE_NASA",
    }


def get_offline_ai_sound_params(planet: str, date_text: str = None):
    if planet not in PLANET_IDS:
        return {"error": "Unknown planet"}

    if date_text:
        date_obj = datetime.strptime(date_text, "%Y-%m-%d")
    else:
        date_obj = datetime.now()

    planet_id = PLANET_IDS[planet]
    year = date_obj.year
    month = date_obj.month
    day_of_year = int(date_obj.strftime("%j"))

    sin_day = math.sin(2 * math.pi * day_of_year / 365.0)
    cos_day = math.cos(2 * math.pi * day_of_year / 365.0)
    sin_month = math.sin(2 * math.pi * month / 12.0)
    cos_month = math.cos(2 * math.pi * month / 12.0)

    x_input = np.array(
        [[
            planet_id,
            year,
            day_of_year,
            sin_day,
            cos_day,
            sin_month,
            cos_month,
        ]]
    )

    prediction = offline_model.predict(x_input)[0]

    frequency = max(20, min(float(prediction[0]), 180))
    air = max(0.01, min(float(prediction[1]), 1.0))
    rumble = max(0.01, min(float(prediction[2]), 1.0))
    darkness = max(0.01, min(float(prediction[3]), 1.0))

    return {
        "frequency": frequency,
        "air": air,
        "rumble": rumble,
        "darkness": darkness,
        "mode": "OFFLINE_AI",
    }


def lowpass_filter(signal, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = min(cutoff / nyquist, 0.99)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return lfilter(b, a, signal)


def highpass_filter(signal, cutoff, fs, order=2):
    nyquist = 0.5 * fs
    normal_cutoff = min(cutoff / nyquist, 0.99)
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return lfilter(b, a, signal)


def create_sound(
    base_freq: float,
    air_amount: float,
    rumble_amount: float,
    darkness: float,
    output_path: str,
):
    sample_rate = 44100
    duration = 12.0

    n = int(sample_rate * duration)
    t = np.linspace(0, duration, n, endpoint=False)

    slow_lfo = np.sin(2 * np.pi * 0.06 * t)

    phase = 2 * np.pi * np.cumsum(base_freq + 0.8 * slow_lfo) / sample_rate
    base = np.sin(phase)

    sub_phase = (
        2 * np.pi * np.cumsum((base_freq * 0.5) + 0.2 * slow_lfo) / sample_rate
    )
    sub = np.sin(sub_phase)

    wide_phase = (
        2 * np.pi * np.cumsum((base_freq * 1.01) + 0.4 * slow_lfo) / sample_rate
    )
    wide = np.sin(wide_phase + 0.7)

    air = np.random.normal(0, 1, n)
    air = lowpass_filter(air, 1800, sample_rate)
    air = highpass_filter(air, 120, sample_rate)

    signal = (
        0.62 * base
        + rumble_amount * sub
        + 0.18 * wide
        + air_amount * air
    )

    cutoff = 220 + (1.0 - darkness) * 240
    signal = lowpass_filter(signal, cutoff, sample_rate)
    signal = highpass_filter(signal, 22, sample_rate)

    fade_in = int(sample_rate * 1.2)
    fade_out = int(sample_rate * 1.5)

    env = np.ones(n)
    env[:fade_in] = np.linspace(0, 1, fade_in)
    env[-fade_out:] = np.linspace(1, 0, fade_out)

    signal *= env

    max_amp = np.max(np.abs(signal))
    if max_amp > 0:
        signal = signal / max_amp * 0.92

    sf.write(output_path, signal.astype(np.float32), sample_rate)


@app.get("/download-sound/{file_name}")
def download_sound(file_name: str):
    file_path = os.path.join("generated_sounds", file_name)

    if not os.path.exists(file_path):
        return {"error": "Sound file not found"}

    return FileResponse(
        path=file_path,
        filename=file_name,
        media_type="audio/wav",
    )


@app.get("/generate-sound")
def generate_sound(planet: str, date: str = None):
    data = get_planet_data(planet, date)

    if "error" not in data:
        speed = float(data["speed_km_s"])
        distance = float(data["distance_km"])
        angle = float(data["angle_deg"])

        base_freq = 40 + (speed * 1.2)
        rumble_amount = min(0.65, 0.15 + speed / 100)
        air_amount = min(0.25, 0.04 + abs(angle) / 900)
        darkness = min(0.95, 0.55 + distance / 5_000_000_000)

        mode = "ONLINE_NASA"

    else:
        ai_params = get_offline_ai_sound_params(planet, date)

        if "error" in ai_params:
            return ai_params

        base_freq = ai_params["frequency"]
        air_amount = ai_params["air"]
        rumble_amount = ai_params["rumble"]
        darkness = ai_params["darkness"]

        speed = None
        distance = None
        angle = None

        mode = "OFFLINE_AI"

    safe_date = date if date else datetime.now().strftime("%Y-%m-%d")
    file_name = f"{planet.lower()}_{safe_date}_{mode.lower()}_sound.wav"
    file_path = os.path.join("generated_sounds", file_name)

    create_sound(
        base_freq=base_freq,
        air_amount=air_amount,
        rumble_amount=rumble_amount,
        darkness=darkness,
        output_path=file_path,
    )

    base_url = os.getenv("BASE_URL", "http://127.0.0.1:8000")

    return {
        "planet": planet,
        "sound_url": f"{base_url}/sounds/{file_name}",
        "download_url": f"{base_url}/download-sound/{file_name}",
        "mode": mode,
        "frequency": round(base_freq, 3),
        "air": round(air_amount, 4),
        "rumble": round(rumble_amount, 4),
        "darkness": round(darkness, 4),
        "speed_km_s": speed,
        "distance_km": distance,
        "angle_deg": angle,
    }