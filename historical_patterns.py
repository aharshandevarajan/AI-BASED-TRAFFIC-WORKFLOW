from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class EventPattern:
    """Simulated historical impact pattern for an event type."""

    event_type: str
    typical_surge_multiplier: float
    radius_deg: float
    lead_minutes: int
    tail_minutes: int
    confidence: float
    example: str


HISTORICAL_PATTERNS: Dict[str, EventPattern] = {
    "sports": EventPattern(
        event_type="sports",
        typical_surge_multiplier=1.60,
        radius_deg=0.035,
        lead_minutes=90,
        tail_minutes=60,
        confidence=0.82,
        example="Previous stadium match days showed sustained queueing near venue.",
    ),
    "concert": EventPattern(
        event_type="concert",
        typical_surge_multiplier=1.45,
        radius_deg=0.03,
        lead_minutes=75,
        tail_minutes=45,
        confidence=0.76,
        example="Concert arrivals cluster in the hour before start; quick dispersal after.",
    ),
    "festival": EventPattern(
        event_type="festival",
        typical_surge_multiplier=1.35,
        radius_deg=0.05,
        lead_minutes=120,
        tail_minutes=90,
        confidence=0.70,
        example="Festival footfall spreads over wider area and longer window.",
    ),
    "protest": EventPattern(
        event_type="protest",
        typical_surge_multiplier=1.80,
        radius_deg=0.06,
        lead_minutes=30,
        tail_minutes=180,
        confidence=0.78,
        example="Road closures cause long tail congestion and spillover routes.",
    ),
    "crowd": EventPattern(
        event_type="crowd",
        typical_surge_multiplier=1.25,
        radius_deg=0.03,
        lead_minutes=45,
        tail_minutes=30,
        confidence=0.55,
        example="Generic crowd reports moderately increase congestion probability.",
    ),
}


def _distance_deg(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def parse_hhmm_to_minutes(hhmm: str) -> Optional[int]:
    try:
        parts = str(hhmm).strip().split(":")
        if len(parts) != 2:
            return None
        h = int(parts[0])
        m = int(parts[1])
        if h < 0 or h > 23 or m < 0 or m > 59:
            return None
        return h * 60 + m
    except Exception:
        return None


def pattern_for_event_type(event_type: str) -> EventPattern:
    return HISTORICAL_PATTERNS.get(str(event_type), HISTORICAL_PATTERNS["crowd"])


def event_window_multiplier(pattern: EventPattern, minutes_now: int, event_minutes: int) -> float:
    """
    Computes time-window multiplier using historical lead/tail minutes.
    """
    dt = event_minutes - minutes_now
    if -pattern.tail_minutes <= dt <= 0:
        return _lerp(pattern.typical_surge_multiplier, 1.10, _clamp(abs(dt) / max(1, pattern.tail_minutes), 0.0, 1.0))
    if 0 < dt <= pattern.lead_minutes:
        # ramps up as event approaches
        return _lerp(1.10, pattern.typical_surge_multiplier, _clamp(1 - (dt / max(1, pattern.lead_minutes)), 0.0, 1.0))
    return 1.0


def affected_by_event(
    hotspot_latlng: Tuple[float, float],
    event_latlng: Optional[Tuple[float, float]],
    pattern: EventPattern,
) -> bool:
    if event_latlng is None:
        return False
    return _distance_deg(hotspot_latlng, event_latlng) <= float(pattern.radius_deg)


def future_congestion_label(current_label: str, surge_multiplier: float, dt_minutes: int) -> str:
    """
    Combines current congestion with event surge to predict future congestion (next 30–60 minutes).
    """
    base = str(current_label)
    if dt_minutes <= 60 and surge_multiplier >= 1.45:
        return "high"
    if dt_minutes <= 90 and surge_multiplier >= 1.25:
        return "medium" if base == "low" else base
    # if event ongoing (dt <= 0) and within tail: maintain elevated
    if dt_minutes <= 0 and surge_multiplier >= 1.25:
        return "high" if base != "low" else "medium"
    return base


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _lerp(a: float, b: float, t: float) -> float:
    return float(a + (b - a) * t)

