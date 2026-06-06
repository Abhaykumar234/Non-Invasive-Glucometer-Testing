# NIR Glucometer Flask API

XGBoost 3-sensor NIR glucose prediction model served via Flask REST API.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# First generate the model pkl files
python three_sensor_nir_FIXED.py

# Then start the API
python app.py
```

API runs at `http://localhost:5000`

## Endpoints

### GET /
Health check.

### POST /predict
Predict glucose from 3-sensor NIR voltage readings.

**Request:**
```json
{
  "v940":  0.45,
  "v1050": 0.72,
  "v1200": 0.58
}
```

**Response:**
```json
{
  "glucose_mg_dl": 98.34,
  "unit": "mg/dL",
  "note": "Research model — LOO-CV MAE 12.4 mg/dL, Zone A 78.4%"
}
```

## Test with curl

```bash
# Health check
curl http://localhost:5000/

# Predict
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"v940": 0.45, "v1050": 0.72, "v1200": 0.58}'
```

## Model Info

| Metric     | Value       |
|------------|-------------|
| Algorithm  | XGBoost     |
| MAE        | 12.4 mg/dL  |
| R²         | 0.81        |
| Zone A     | 78.4%       |
| Validation | LOO-CV, n=26|

Input order: `[V_940nm, V_1050nm, V_1200nm]`
