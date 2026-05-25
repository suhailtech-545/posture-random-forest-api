# Render FastAPI Random Forest Backend

Backend untuk alur:

ESP32 -> Render FastAPI -> Firebase Realtime Database -> Flutter

## File penting

- `main.py` = API FastAPI untuk prediksi Random Forest
- `requirements.txt` = library Python untuk Render
- `runtime.txt` = versi Python
- `rf_3imu_1flex_posture_model.pkl` = file model, tambahkan sendiri ke folder ini

## Render Settings

- Language: Python 3
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

## Environment Variables Render

Opsional jika ingin hasil prediksi otomatis masuk Firebase:

- `FIREBASE_DATABASE_URL`
- `FIREBASE_SERVICE_ACCOUNT_JSON`
- `MODEL_PATH` = `rf_3imu_1flex_posture_model.pkl`

## Endpoint

- `GET /` untuk cek API
- `GET /health` untuk cek model dan Firebase
- `POST /predict` untuk prediksi

Contoh body JSON:

```json
{
  "device_id": "alat_001",
  "imu1_ax": 0.12,
  "imu1_ay": 0.03,
  "imu1_az": 0.98,
  "imu2_ax": 0.15,
  "imu2_ay": 0.04,
  "imu2_az": 0.96,
  "imu3_ax": 0.11,
  "imu3_ay": 0.05,
  "imu3_az": 0.97,
  "flex_resistance_ohm": 48500,
  "pitch": 48.5,
  "angular_velocity": 65.2
}
```
