# Smart Traffic Signal Optimization System

This is a simple, demo-ready web application that simulates **AI-driven smart traffic signal control** using an LSTM model and real-time traffic data simulation.

Backend is built with **Flask + TensorFlow/Keras**, frontend is a **vanilla HTML/CSS/JS dashboard** using **Chart.js**.

---

## 1. Features

- **Traffic prediction** using an LSTM model trained on sample (simulated) data
- **Real-time simulation** (auto-updating every few seconds)
- **Adaptive signal timing** based on predicted congestion level:
  - High → longer green time
  - Medium → balanced timing
  - Low → shorter green time
- **Emergency vehicle priority** (randomly simulated, extends green time)
- Dashboard shows:
  - Current traffic level and vehicle count
  - Predicted congestion (low / medium / high)
  - Signal timing (green/yellow/red seconds)
  - Chart of traffic over time

---

## 2. Project Structure

- `app.py` – Flask backend + REST APIs
- `model_train.py` – LSTM model training script
- `traffic_data.csv` – Sample/simulated traffic dataset
- `traffic_lstm.h5` – Saved LSTM model (created after training)
- `scaler_min.npy`, `scaler_max.npy`, `label_classes.npy` – Preprocessing artifacts
- `static/index.html` – Web dashboard UI
- `static/style.css` – Dashboard styling
- `static/script.js` – Frontend logic + Chart.js + real-time polling
- `requirements.txt` – Python dependencies

---

## 3. Setup Instructions

### 3.1. Create and activate virtual environment (recommended)

```bash
cd traffic
python -m venv venv
venv\Scripts\activate  # on Windows
```

### 3.2. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: Installing TensorFlow can take some time and may require Python 3.10/3.11.

---

## 4. Train the LSTM model

This step uses the sample dataset in `traffic_data.csv` to train a simple LSTM that predicts congestion level.

```bash
python model_train.py
```

What this script does:

- Loads `traffic_data.csv`
- Converts time to minutes from midnight
- Scales features (`minutes`, `vehicle_count`) using `MinMaxScaler`
- Encodes `congestion_level` as low/medium/high
- Creates short time-series sequences
- Trains a small LSTM model
- Saves:
  - `traffic_lstm.h5` – trained model
  - `scaler_min.npy`, `scaler_max.npy`, `label_classes.npy` – preprocessing objects

After this, the Flask app can load and use the trained model.

---

## 5. Run the web application

Start the Flask server:

```bash
python app.py
```

Then open a browser and go to:

```text
http://127.0.0.1:5000/
```

You should see:

- Backend status (shows whether the LSTM model is loaded)
- A button to **Start Simulation**
- A live **traffic chart**
- Current and predicted congestion levels
- Dynamic **signal timing** and **signal light visualization**

Click **Start Simulation** to begin polling the backend every few seconds.

---

## 6. API Endpoints (Backend)

- `GET /api/status`
  - Health check for backend
  - Returns `{ status: "ok", model_loaded: true/false }`

- `GET /api/simulate`
  - Simulates the next time step of traffic
  - Uses either the trained LSTM model or a simple rule-based fallback if the model is missing
  - Returns JSON:

    ```json
    {
      "timestamp": "...",
      "sim_step": 1,
      "current": {
        "vehicle_count": 120,
        "true_congestion": "high",
        "hour": 8
      },
      "prediction": {
        "congestion": "high",
        "probs": [ ... ]
      },
      "signal": {
        "green": 60,
        "yellow": 5,
        "red": 25,
        "cycle": 90
      },
      "emergency": false
    }
    ```

The frontend uses this response to update the dashboard.

---

## 7. Demo Flow (for Presentation)

1. **Explain the problem**: urban traffic congestion and inefficient fixed-time signals.
2. **Show the dataset** (`traffic_data.csv`):
   - Time, vehicle count, congestion level (low/medium/high)
   - Highlight morning (7–9 AM) and evening (5–7 PM) peaks.
3. **Explain the model** (`model_train.py`):
   - Input: short sequences of time + vehicle counts
   - Model: LSTM → Dense → softmax (3 classes)
   - Output: predicted congestion level.
4. **Run training (or show pre-trained model)**:
   - `python model_train.py`
5. **Start the app**:
   - `python app.py`
   - Open `http://127.0.0.1:5000/`
6. **Live demo**:
   - Show backend status (model loaded).
   - Click **Start Simulation**.
   - Point out:
     - Traffic chart evolving in real-time.
     - Predicted congestion changing (low/medium/high).
     - Signal timing adapting automatically.
     - Occasional **emergency priority** events extending green time.
7. **Wrap-up**:
   - Discuss how this demo could be connected to real sensors / Google Maps traffic APIs.
   - Mention potential extensions like multi-intersection coordination, route suggestions, and violation detection.

---

## 8. Possible Enhancements

If you want to extend this project:

- Add **multiple intersections** with separate signals.
- Integrate **real Google Maps / other traffic APIs** for live data.
- Add **route suggestion** logic on top of the predicted congestion.
- Simulate or detect **traffic violations** (e.g., red-light jumping events) on the frontend.
- Containerize with Docker for easier deployment.

# AI-BASED-TRAFFIC-WORKFLOW
