import os
import json
import time
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Firebase Admin optional: aplikasi tetap jalan walaupun env Firebase belum diisi
try:
    import firebase_admin
    from firebase_admin import credentials, db
except Exception:
    firebase_admin = None
    credentials = None
    db = None

app = FastAPI(title="Posture Random Forest API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "rf_3imu_1flex_posture_model.pkl")
FIREBASE_DATABASE_URL = os.getenv("FIREBASE_DATABASE_URL")
FIREBASE_SERVICE_ACCOUNT_JSON = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")

model = None
feature_cols = None
firebase_ready = False

DEFAULT_FEATURE_COLS = [
    "IMU 1 - Acceleration X",
    "IMU 1 - Acceleration Y",
    "IMU 1 - Acceleration Z",
    "IMU 2 - Acceleration X",
    "IMU 2 - Acceleration Y",
    "IMU 2 - Acceleration Z",
    "IMU 3 - Acceleration X",
    "IMU 3 - Acceleration Y",
    "IMU 3 - Acceleration Z",
    "Flex_Resistance_Ohm",
    "Pitch",
    "Angular_Velocity",
]


class SensorData(BaseModel):
    device_id: str = "alat_001"

    imu1_ax: float
    imu1_ay: float
    imu1_az: float

    imu2_ax: float
    imu2_ay: float
    imu2_az: float

    imu3_ax: float
    imu3_ay: float
    imu3_az: float

    flex_resistance_ohm: float
    pitch: float
    angular_velocity: float

    timestamp: Optional[int] = None


def load_model():
    global model, feature_cols

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model tidak ditemukan: {MODEL_PATH}. "
            "Upload file rf_3imu_1flex_posture_model.pkl ke repository Render."
        )

    model_package = joblib.load(MODEL_PATH)

    # Kompatibel dengan model dari notebook: dictionary berisi pipeline dan feature_cols
    if isinstance(model_package, dict):
        model = model_package.get("pipeline") or model_package.get("model")
        feature_cols = model_package.get("feature_cols", DEFAULT_FEATURE_COLS)
    else:
        model = model_package
        feature_cols = DEFAULT_FEATURE_COLS

    if model is None:
        raise RuntimeError("Model gagal dimuat. Pastikan isi file .pkl benar.")


def init_firebase():
    global firebase_ready

    if firebase_admin is None:
        firebase_ready = False
        return

    if not FIREBASE_DATABASE_URL or not FIREBASE_SERVICE_ACCOUNT_JSON:
        firebase_ready = False
        return

    try:
        service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT_JSON)
        cred = credentials.Certificate(service_account_info)

        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred, {
                "databaseURL": FIREBASE_DATABASE_URL
            })

        firebase_ready = True
    except Exception as e:
        print("Firebase init error:", e)
        firebase_ready = False


@app.on_event("startup")
def startup_event():
    load_model()
    init_firebase()


@app.get("/")
def home():
    return {
        "message": "Posture Random Forest API is running",
        "predict_endpoint": "/predict",
        "model_path": MODEL_PATH,
        "firebase_ready": firebase_ready
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "firebase_ready": firebase_ready
    }


@app.post("/predict")
def predict(data: SensorData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model belum dimuat")

    ts = data.timestamp or int(time.time() * 1000)

    input_dict = {
        "IMU 1 - Acceleration X": data.imu1_ax,
        "IMU 1 - Acceleration Y": data.imu1_ay,
        "IMU 1 - Acceleration Z": data.imu1_az,
        "IMU 2 - Acceleration X": data.imu2_ax,
        "IMU 2 - Acceleration Y": data.imu2_ay,
        "IMU 2 - Acceleration Z": data.imu2_az,
        "IMU 3 - Acceleration X": data.imu3_ax,
        "IMU 3 - Acceleration Y": data.imu3_ay,
        "IMU 3 - Acceleration Z": data.imu3_az,
        "Flex_Resistance_Ohm": data.flex_resistance_ohm,
        "Pitch": data.pitch,
        "Angular_Velocity": data.angular_velocity,
    }

    try:
        input_df = pd.DataFrame([input_dict])
        input_df = input_df[feature_cols]

        prediction = int(model.predict(input_df)[0])
        status = "Abnormal" if prediction == 1 else "Normal"

        probability_abnormal = None
        if hasattr(model, "predict_proba"):
            probability_abnormal = float(model.predict_proba(input_df)[0][1])

        result = {
            "device_id": data.device_id,
            "prediction": prediction,
            "status": status,
            "probability_abnormal": probability_abnormal,
            "timestamp": ts,
            "sensor": {
                "imu1_ax": data.imu1_ax,
                "imu1_ay": data.imu1_ay,
                "imu1_az": data.imu1_az,
                "imu2_ax": data.imu2_ax,
                "imu2_ay": data.imu2_ay,
                "imu2_az": data.imu2_az,
                "imu3_ax": data.imu3_ax,
                "imu3_ay": data.imu3_ay,
                "imu3_az": data.imu3_az,
                "flex_resistance_ohm": data.flex_resistance_ohm,
                "pitch": data.pitch,
                "angular_velocity": data.angular_velocity,
            }
        }

        firebase_saved = False
        if firebase_ready:
            latest_ref = db.reference(f"devices/{data.device_id}/latest")
            history_ref = db.reference(f"devices/{data.device_id}/history")

            latest_ref.set(result)
            history_ref.push(result)
            firebase_saved = True

        result["firebase_saved"] = firebase_saved
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
