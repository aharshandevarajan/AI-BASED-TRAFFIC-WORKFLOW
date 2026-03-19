import os
from datetime import UTC, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, request
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

from historical_patterns import (
    affected_by_event,
    event_window_multiplier,
    future_congestion_label,
    parse_hhmm_to_minutes,
    pattern_for_event_type,
)
from social_media import detect_events_from_feed, simulate_trusted_social_feed


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "traffic_lstm.h5")
SCALER_MIN_PATH = os.path.join(BASE_DIR, "scaler_min.npy")
SCALER_MAX_PATH = os.path.join(BASE_DIR, "scaler_max.npy")
LABEL_CLASSES_PATH = os.path.join(BASE_DIR, "label_classes.npy")

DEMO_MODE = True  # stable simulated control-room demo output

# Government control-room demo configuration (hotspots + events)
# Distances are rough (lat/lng degrees) since we avoid extra geo deps.
CITY_CONFIG = {
    "Chennai": {
        "center": (13.0827, 80.2707),
        "zoom": 12,
        "hotspots": [
            {"id": "chn_anna_nagar", "name": "Anna Nagar", "lat": 13.0878, "lng": 80.2137},
            {"id": "chn_t_nagar", "name": "T. Nagar", "lat": 13.0418, "lng": 80.2337},
            {"id": "chn_guindy", "name": "Guindy", "lat": 13.0109, "lng": 80.2157},
            {"id": "chn_omr_sholinganallur", "name": "OMR - Sholinganallur", "lat": 12.8996, "lng": 80.2279},
            {"id": "chn_mylapore", "name": "Mylapore", "lat": 13.0339, "lng": 80.2690},
        ],
        "events": [
            {"id": "chn_ipl", "location": "Chepauk Stadium", "event": "IPL Match", "time_minutes": 19 * 60, "lat": 13.0621, "lng": 80.2797},
            {"id": "chn_fest", "location": "Marina Beach", "event": "Cultural Festival", "time_minutes": 18 * 60 + 30, "lat": 13.0500, "lng": 80.2824},
        ],
    },
    "Bangalore": {
        "center": (12.9716, 77.5946),
        "zoom": 12,
        "hotspots": [
            {"id": "blr_mg_road", "name": "MG Road", "lat": 12.9756, "lng": 77.6066},
            {"id": "blr_e_city", "name": "Electronic City", "lat": 12.8452, "lng": 77.6602},
            {"id": "blr_whitefield", "name": "Whitefield", "lat": 12.9698, "lng": 77.7499},
            {"id": "blr_hebbal", "name": "Hebbal", "lat": 13.0358, "lng": 77.5970},
            {"id": "blr_majestic", "name": "Majestic", "lat": 12.9763, "lng": 77.5713},
        ],
        "events": [
            {"id": "blr_concert", "location": "Palace Grounds", "event": "Live Concert", "time_minutes": 20 * 60, "lat": 13.0067, "lng": 77.5921},
            {"id": "blr_match", "location": "Chinnaswamy Stadium", "event": "Cricket Match", "time_minutes": 19 * 60 + 30, "lat": 12.9788, "lng": 77.5995},
        ],
    },
    "Coimbatore": {
        "center": (11.0168, 76.9558),
        "zoom": 13,
        "hotspots": [
            {"id": "cbe_gandhipuram", "name": "Gandhipuram", "lat": 11.0176, "lng": 76.9674},
            {"id": "cbe_ukkadam", "name": "Ukkadam", "lat": 10.9902, "lng": 76.9614},
            {"id": "cbe_race_course", "name": "Race Course", "lat": 11.0076, "lng": 76.9629},
            {"id": "cbe_rs_puram", "name": "R.S. Puram", "lat": 11.0072, "lng": 76.9485},
        ],
        "events": [
            {"id": "cbe_fair", "location": "CODISSIA", "event": "Trade Fair", "time_minutes": 17 * 60 + 45, "lat": 11.0418, "lng": 77.0285},
        ],
    },
}

# Simulation state per city/hotspot (stable across polls)
SIM_STATE = {
    "by_city": {
        city: {
            "step": 0,
            "buffers": {h["id"]: [] for h in cfg["hotspots"]},
            "ema_scores": {h["id"]: None for h in cfg["hotspots"]},
        }
        for city, cfg in CITY_CONFIG.items()
    }
}


def load_preprocessing_objects():
    data_min = np.load(SCALER_MIN_PATH)
    data_max = np.load(SCALER_MAX_PATH)
    scaler = MinMaxScaler()
    scaler.data_min_ = data_min
    scaler.data_max_ = data_max
    scaler.data_range_ = data_max - data_min
    # Avoid divide-by-zero if any feature has zero range
    safe_range = np.where(scaler.data_range_ == 0, 1.0, scaler.data_range_)
    scaler.scale_ = 1.0 / safe_range
    scaler.min_ = -data_min * scaler.scale_

    label_classes = np.load(LABEL_CLASSES_PATH, allow_pickle=True)
    return scaler, label_classes


def load_lstm_model():
    model = load_model(MODEL_PATH)
    scaler, label_classes = load_preprocessing_objects()
    return model, scaler, label_classes


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _stable_rng(seed_parts: Tuple) -> np.random.Generator:
    seed_str = "|".join(str(x) for x in seed_parts)
    seed = abs(hash(seed_str)) % (2**32)
    return np.random.default_rng(seed)


def _distance_deg(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    # quick Euclidean in degrees (fine for a demo dashboard)
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def simulate_hotspot_traffic(city: str, hotspot_id: str, step: int, hotspot_bias: float, surge_factor: float) -> Dict:
    """
    Stable, predictable simulation:
    - 5-minute steps over a day.
    - Peak hours: 7–9 and 17–20.
    - hotspot_bias varies typical volume by location.
    - surge_factor boosts volume near events.
    """
    minutes = (step * 5) % (24 * 60)
    hour = minutes // 60

    if 7 <= hour < 9 or 17 <= hour < 20:
        base = 105
    elif 6 <= hour < 7 or 9 <= hour < 10 or 16 <= hour < 17 or 20 <= hour < 21:
        base = 70
    else:
        base = 35

    rng = _stable_rng((city, hotspot_id, step))
    noise = int(rng.integers(-9, 10))
    vehicle_count = int(base * hotspot_bias * surge_factor + noise)
    vehicle_count = max(vehicle_count, 0)

    # "true" congestion from count thresholds (for demo truth)
    if vehicle_count < 45:
        true_congestion = "low"
    elif vehicle_count <= 85:
        true_congestion = "medium"
    else:
        true_congestion = "high"

    return {
        "time_minutes": int(minutes),
        "hour": int(hour),
        "vehicle_count": int(vehicle_count),
        "true_congestion": true_congestion,
    }


def compute_signal_timing(congestion_level: str) -> Dict:
    """
    Simple rule‑based signal timing (in seconds).
    Includes optional emergency vehicle priority.
    """
    base_cycle = 90

    if congestion_level == "high":
        green = 60
        yellow = 5
        red = base_cycle - green - yellow
    elif congestion_level == "medium":
        green = 45
        yellow = 5
        red = base_cycle - green - yellow
    else:
        # low
        green = 30
        yellow = 5
        red = base_cycle - green - yellow

    return {"green": green, "yellow": yellow, "red": red, "cycle": base_cycle}


def vehicle_count_to_rule_congestion(vehicle_count: int) -> str:
    if vehicle_count < 40:
        return "low"
    if vehicle_count <= 70:
        return "medium"
    return "high"


def congestion_score_from_vehicle_count(vehicle_count: int) -> float:
    """
    Maps vehicle_count to a score in [0,1] aligned with our label thresholds:
      low <0.3, medium <0.7, high >=0.7
    This ensures "exact output" consistency between counts and displayed level.
    """
    vc = float(max(vehicle_count, 0))
    # Piecewise-linear calibration around the same thresholds as vehicle_count_to_rule_congestion
    if vc < 40:
        # 0..40 -> 0.05..0.29
        return float(0.05 + (0.24 * (vc / 40.0)))
    if vc <= 70:
        # 40..70 -> 0.30..0.69
        return float(0.30 + (0.39 * ((vc - 40.0) / 30.0)))
    # 70..200+ -> 0.70..0.98 (cap)
    return float(min(0.70 + 0.28 * ((vc - 70.0) / 130.0), 0.98))


def clamp_label_to_vehicle_count(vehicle_count: int, label: str) -> str:
    """
    Enforce correctness at extremes:
    - if vehicle_count is clearly HIGH by rules, never output LOW/MEDIUM
    - if clearly LOW by rules, never output MEDIUM/HIGH
    """
    rule = vehicle_count_to_rule_congestion(vehicle_count)
    if rule == "high":
        return "high"
    if rule == "low":
        return "low"
    return str(label)


def ema_update(prev: Optional[float], current: float, alpha: float = 0.35) -> float:
    if prev is None:
        return float(current)
    return float(alpha * float(current) + (1.0 - alpha) * float(prev))


def congestion_label_from_score(score_0_1: float) -> str:
    # thresholds requested by user
    if score_0_1 < 0.3:
        return "low"
    if score_0_1 < 0.7:
        return "medium"
    return "high"


def score_from_class_probs(probs: np.ndarray, label_classes: np.ndarray) -> float:
    """
    Convert softmax probabilities to a numeric congestion score in [0, 1].
    Uses expected value over class -> score mapping.
    """
    class_to_score = {"low": 0.15, "medium": 0.5, "high": 0.85}
    scores = np.array([class_to_score.get(str(c), 0.5) for c in label_classes], dtype=float)
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 1 or probs.size != scores.size:
        return 0.5
    return float(np.clip(np.sum(probs * scores), 0.0, 1.0))


def signal_state_from_congestion(congestion_level: str) -> str:
    # Map congestion -> signal color (as requested)
    # HIGH -> GREEN, MEDIUM -> YELLOW, LOW -> RED
    if congestion_level == "high":
        return "green"
    if congestion_level == "medium":
        return "yellow"
    return "red"


app = Flask(__name__, static_folder="static", template_folder="templates")

try:
    MODEL, SCALER, LABEL_CLASSES = load_lstm_model()
except Exception:
    MODEL, SCALER, LABEL_CLASSES = None, None, None


@app.route("/api/status")
def api_status():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": MODEL is not None,
            "demo_mode": bool(DEMO_MODE),
            "cities": sorted(list(CITY_CONFIG.keys())),
        }
    )


SIM_STEP = 0
SEQ_LEN = 5
FEATURE_BUFFER = []  # list of scaled feature rows, each shape (2,)


@app.route("/api/simulate")
def api_simulate():
    global SIM_STEP
    global FEATURE_BUFFER
    SIM_STEP += 1

    current = simulate_current_traffic(SIM_STEP)

    minutes = current["time_minutes"]
    vehicle_count = current["vehicle_count"]

    features = np.array([[minutes, vehicle_count]], dtype=float)
    features_scaled = SCALER.transform(features) if SCALER is not None else features / np.array([[24 * 60, 200]])
    FEATURE_BUFFER.append(features_scaled[0])
    FEATURE_BUFFER = FEATURE_BUFFER[-SEQ_LEN:]
    while len(FEATURE_BUFFER) < SEQ_LEN:
        FEATURE_BUFFER.insert(0, FEATURE_BUFFER[0])
    seq = np.array(FEATURE_BUFFER, dtype=float)[np.newaxis, :, :]  # (1, 5, 2)

    rule_label = vehicle_count_to_rule_congestion(vehicle_count)
    probs_list = [0.0, 0.0, 0.0]
    model_score = None
    model_label = None

    if MODEL is not None and LABEL_CLASSES is not None:
        probs = MODEL.predict(seq, verbose=0)[0]
        probs_list = [float(p) for p in np.atleast_1d(probs)]
        model_score = score_from_class_probs(probs, LABEL_CLASSES)
        model_label = congestion_label_from_score(model_score)

        # If model looks unrealistic (e.g., constant near-high while vehicles are low), fallback to rule
        if (vehicle_count < 40 and model_score >= 0.7) or np.allclose(np.std(probs), 0.0, atol=1e-3):
            pred_label = rule_label
            pred_score = {"low": 0.15, "medium": 0.5, "high": 0.85}[rule_label]
            used = "rule_fallback"
        else:
            pred_label = model_label
            pred_score = float(model_score)
            used = "lstm"
    else:
        pred_label = rule_label
        pred_score = {"low": 0.15, "medium": 0.5, "high": 0.85}[rule_label]
        used = "rule_only"

    signal = compute_signal_timing(pred_label)
    signal_state = signal_state_from_congestion(pred_label)

    # Emergency vehicle simulation: randomly 5% chance
    emergency = bool(np.random.rand() < 0.05)
    if emergency:
        signal["green"] += 15
        signal["cycle"] += 15
        signal_state = "green"

    now_iso = datetime.now(UTC).isoformat()

    # Debug prints (backend console)
    print(
        f"[SIM] step={SIM_STEP} vehicles={vehicle_count} true={current['true_congestion']} "
        f"pred_score={pred_score:.3f} pred={pred_label} signal={signal_state} used={used} "
        f"model_score={(model_score if model_score is not None else 'n/a')}"
    )

    return jsonify(
        {
            "timestamp": now_iso,
            "sim_step": SIM_STEP,
            "current": {
                "vehicle_count": current["vehicle_count"],
                "true_congestion": current["true_congestion"],
                "hour": current["hour"],
            },
            "prediction": {
                "value": float(pred_score),
                "congestion": pred_label,
                "thresholds": {"low": [0.0, 0.3], "medium": [0.3, 0.7], "high": [0.7, 1.0]},
                "used": used,
                "model_value": float(model_score) if model_score is not None else None,
                "model_congestion": model_label,
                "probs": probs_list,
            },
            "signal": {**signal, "state": signal_state},
            "emergency": emergency,
        }
    )


def _event_surge_multiplier(minutes_now: int, event_time_minutes: int) -> float:
    """
    Returns a surge multiplier based on time to event.
    - 0–30 min: strong surge
    - 30–90 min: moderate
    - Otherwise: none
    """
    # If event already started in the simulated day, keep some tail for 45 mins
    dt = event_time_minutes - minutes_now
    if -45 <= dt <= 30:
        return 1.55
    if 30 < dt <= 90:
        return 1.25
    return 1.0


def _format_hhmm(minutes_now: int) -> str:
    h = (minutes_now // 60) % 24
    m = minutes_now % 60
    return f"{h:02d}:{m:02d}"


@app.route("/api/control_room")
def api_control_room():
    """
    Government Traffic Control Room payload:
    - city selector
    - multi-hotspot predictions
    - map marker colors
    - social/event detection + alerts
    - coordination logic for nearby hotspots
    """
    city = request.args.get("city", "Bangalore")
    if city not in CITY_CONFIG:
        city = "Bangalore"

    cfg = CITY_CONFIG[city]
    city_state = SIM_STATE["by_city"][city]
    city_state["step"] += 1
    step = int(city_state["step"])
    minutes_now = (step * 5) % (24 * 60)

    # 1) Trusted social media/news feed (simulated) + keyword detection
    social_feed = simulate_trusted_social_feed(CITY_CONFIG, minutes_now=minutes_now, seed="gov-control-room")
    detected_events = [e for e in detect_events_from_feed(social_feed) if e.get("city") == city]

    # 2) Historical pattern analysis + event-aware surges
    # Build "event impacts" list used by hotspots (time window + radius check)
    event_impacts = []
    event_alerts = []
    for ev in detected_events:
        ev_minutes = parse_hhmm_to_minutes(str(ev.get("time")))
        if ev_minutes is None:
            continue
        pattern = pattern_for_event_type(str(ev.get("type")))
        mult = event_window_multiplier(pattern, minutes_now=minutes_now, event_minutes=ev_minutes)
        dt = int(ev_minutes - minutes_now)

        # alert window (lead + tail from pattern)
        if -(pattern.tail_minutes) <= dt <= pattern.lead_minutes:
            expected = "high" if (dt <= 60 and mult >= 1.45) or (dt <= 0 and mult >= 1.25) else "medium"
            event_alerts.append(
                {
                    "location": ev.get("location"),
                    "event": ev.get("event"),
                    "time": ev.get("time"),
                    "source": ev.get("source"),
                    "verified": True,
                    "type": ev.get("type"),
                    "keywords": ev.get("keywords", []),
                    "minutes_to_event": int(dt),
                    "expected_congestion": expected,
                    "historical": {
                        "confidence": float(pattern.confidence),
                        "typical_surge_multiplier": float(pattern.typical_surge_multiplier),
                        "example": pattern.example,
                    },
                }
            )

        ev_lat = ev.get("lat")
        ev_lng = ev.get("lng")
        ev_latlng = (float(ev_lat), float(ev_lng)) if ev_lat is not None and ev_lng is not None else None
        event_impacts.append({"event": ev, "event_minutes": int(ev_minutes), "pattern": pattern, "mult": float(mult), "dt": int(dt), "latlng": ev_latlng})

    # Hotspot predictions
    hotspots_out: List[Dict] = []
    # Provide a deterministic per-hotspot bias so each location feels distinct
    for idx, h in enumerate(cfg["hotspots"]):
        hotspot_bias = 0.85 + (idx % 5) * 0.08  # 0.85..1.17 repeating

        surge_factor = 1.0
        affected_events = []
        for impact in event_impacts:
            pattern = impact["pattern"]
            if not affected_by_event((h["lat"], h["lng"]), impact["latlng"], pattern):
                continue
            surge_factor = max(surge_factor, float(impact["mult"]))
            affected_events.append(
                {
                    "location": impact["event"].get("location"),
                    "event": impact["event"].get("event"),
                    "time": impact["event"].get("time"),
                    "type": impact["event"].get("type"),
                    "minutes_to_event": int(impact["dt"]),
                    "surge_multiplier": float(impact["mult"]),
                    "historical_confidence": float(pattern.confidence),
                }
            )

        current = simulate_hotspot_traffic(city, h["id"], step, hotspot_bias=hotspot_bias, surge_factor=surge_factor)
        minutes = current["time_minutes"]
        vehicle_count = current["vehicle_count"]

        features = np.array([[minutes, vehicle_count]], dtype=float)
        features_scaled = SCALER.transform(features) if SCALER is not None else features / np.array([[24 * 60, 200]])

        buf = city_state["buffers"].setdefault(h["id"], [])
        buf.append(features_scaled[0])
        buf = buf[-SEQ_LEN:]
        city_state["buffers"][h["id"]] = buf
        while len(buf) < SEQ_LEN:
            buf.insert(0, buf[0])
        seq = np.array(buf, dtype=float)[np.newaxis, :, :]

        rule_label = vehicle_count_to_rule_congestion(vehicle_count)
        rule_score = congestion_score_from_vehicle_count(vehicle_count)
        probs_list = [0.0, 0.0, 0.0]
        model_score = None
        model_label = None

        if MODEL is not None and LABEL_CLASSES is not None:
            probs = MODEL.predict(seq, verbose=0)[0]
            probs_list = [float(p) for p in np.atleast_1d(probs)]
            model_score = score_from_class_probs(probs, LABEL_CLASSES)
            model_label = congestion_label_from_score(model_score)

            # same sanity fallback
            if (vehicle_count < 40 and model_score >= 0.7) or np.allclose(np.std(probs), 0.0, atol=1e-3):
                pred_label = rule_label
                pred_score = float(rule_score)
                used = "rule_fallback"
            else:
                # Blend model + rule for stability, then clamp at extremes for correctness
                blended = 0.55 * float(model_score) + 0.45 * float(rule_score)
                prev = city_state.get("ema_scores", {}).get(h["id"])
                smooth = ema_update(prev, blended, alpha=0.35)
                if "ema_scores" in city_state:
                    city_state["ema_scores"][h["id"]] = float(smooth)

                pred_score = float(smooth)
                pred_label = congestion_label_from_score(pred_score)
                pred_label = clamp_label_to_vehicle_count(vehicle_count, pred_label)
                used = "lstm_smooth"
        else:
            pred_label = rule_label
            pred_score = float(rule_score)
            used = "rule_only"

        signal = compute_signal_timing(pred_label)
        signal_state = signal_state_from_congestion(pred_label)

        # Emergency: stable per hotspot/step, 4% chance
        rng = _stable_rng((city, h["id"], "emg", step))
        emergency = bool(rng.random() < 0.04)
        if emergency:
            signal["green"] += 15
            signal["cycle"] += 15
            signal_state = "green"

        # Ensure displayed prediction is "exact" w.r.t vehicle count at extremes
        pred_label = clamp_label_to_vehicle_count(vehicle_count, pred_label)

        # Future congestion prediction (next 30–60 minutes) using event timing + historical patterns
        # Use the most influential event for this hotspot (highest surge)
        future_label = pred_label
        future_reason = "baseline"
        future_horizon_min = 45
        if affected_events:
            top = max(affected_events, key=lambda x: float(x.get("surge_multiplier", 1.0)))
            future_label = future_congestion_label(pred_label, float(top["surge_multiplier"]), int(top["minutes_to_event"]))
            future_reason = f"event:{top.get('type')}"

        hotspots_out.append(
            {
                "id": h["id"],
                "name": h["name"],
                "lat": float(h["lat"]),
                "lng": float(h["lng"]),
                "current": {
                    "vehicle_count": int(vehicle_count),
                    "true_congestion": str(current["true_congestion"]),
                },
                "prediction": {
                    "value": float(pred_score),
                    "congestion": str(pred_label),
                    "used": str(used),
                    "probs": probs_list,
                    "model_value": float(model_score) if model_score is not None else None,
                    "model_congestion": model_label,
                },
                "future": {
                    "horizon_minutes": int(future_horizon_min),
                    "congestion": str(future_label),
                    "reason": str(future_reason),
                },
                "signal": {**signal, "state": str(signal_state)},
                "emergency": bool(emergency),
                "surge_factor": float(surge_factor),
                "event_impact": {"affected": bool(len(affected_events) > 0), "events": affected_events},
            }
        )

    # Smart coordination: if >=2 nearby HIGH, boost green and mark group
    coord_groups = []
    high_idxs = [i for i, h in enumerate(hotspots_out) if h["prediction"]["congestion"] == "high"]
    used_in_group = set()
    group_id = 0
    for i in high_idxs:
        if i in used_in_group:
            continue
        a = hotspots_out[i]
        group = [i]
        for j in high_idxs:
            if j == i or j in used_in_group:
                continue
            b = hotspots_out[j]
            if _distance_deg((a["lat"], a["lng"]), (b["lat"], b["lng"])) <= 0.04:  # ~4km
                group.append(j)
        if len(group) >= 2:
            group_id += 1
            gid = f"SYNC-{group_id}"
            for k in group:
                used_in_group.add(k)
                hotspots_out[k]["signal"]["green"] = int(hotspots_out[k]["signal"]["green"] + 10)
                hotspots_out[k]["signal"]["cycle"] = int(hotspots_out[k]["signal"]["cycle"] + 10)
                hotspots_out[k]["coordination"] = {"group": gid, "policy": "nearby_high_sync", "green_bonus": 10}
            coord_groups.append({"group": gid, "hotspot_ids": [hotspots_out[k]["id"] for k in group]})

    now_iso = datetime.now(UTC).isoformat()

    # City-level future forecast: aggregate from hotspots (future labels)
    future_counts = {"low": 0, "medium": 0, "high": 0}
    for h in hotspots_out:
        lvl = str(h.get("future", {}).get("congestion", "low"))
        if lvl in future_counts:
            future_counts[lvl] += 1
    city_future = "high" if future_counts["high"] else ("medium" if future_counts["medium"] else "low")

    return jsonify(
        {
            "timestamp": now_iso,
            "city": city,
            "sim": {"step": step, "time_minutes": int(minutes_now), "time_hhmm": _format_hhmm(int(minutes_now))},
            "map": {"center": {"lat": float(cfg["center"][0]), "lng": float(cfg["center"][1])}, "zoom": int(cfg["zoom"])},
            "hotspots": hotspots_out,
            "events": {
                "alerts": event_alerts,
                "count": int(len(event_alerts)),
                "trusted_sources_only": True,
                "keywords": ["match", "concert", "festival", "protest", "crowd"],
            },
            "social": {
                "feed": [p for p in social_feed if p.get("city") == city],
                "detected_verified_events": detected_events,
            },
            "forecast": {
                "horizon_minutes": 45,
                "city_future_congestion": city_future,
                "breakdown": future_counts,
            },
            "coordination": {"groups": coord_groups, "enabled": True},
        }
    )


@app.route("/")
def index():
    # Simple static frontend will be served
    return app.send_static_file("index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

