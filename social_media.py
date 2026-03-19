from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


KEYWORDS = ("match", "concert", "festival", "protest", "crowd")


@dataclass(frozen=True)
class SocialPost:
    city: str
    location: str
    event: str
    time_hhmm: str
    source: str
    verified: bool

    # optional geo (used for hotspot proximity)
    lat: Optional[float] = None
    lng: Optional[float] = None


def _stable_rng(seed_parts: Tuple) -> np.random.Generator:
    seed_str = "|".join(str(x) for x in seed_parts)
    seed = abs(hash(seed_str)) % (2**32)
    return np.random.default_rng(seed)


def simulate_trusted_social_feed(city_configs: Dict, minutes_now: int, seed: str = "gov-demo") -> List[Dict]:
    """
    Simulates trusted social media/news feeds.
    Output shape is JSON-serializable dicts.
    Only some items are verified; callers should filter verified items.
    """
    feed: List[Dict] = []
    rng = _stable_rng((seed, minutes_now))

    for city, cfg in city_configs.items():
        # use configured events as "news posts"
        for ev in cfg.get("events", []):
            # Some items are verified; keep deterministic but not all
            verified = bool((abs(hash((seed, city, ev["id"]))) % 100) < 80)
            # Variation in phrasing to exercise keyword detection
            templates = [
                "{event} expected at {location} around {time}. Crowd building.",
                "Traffic advisory: {event} near {location} at {time}.",
                "Update: {event} scheduled for {time} at {location}.",
                "News: {event} at {location}, gates open before {time}.",
            ]
            text = templates[int(rng.integers(0, len(templates)))].format(
                event=ev["event"], location=ev["location"], time=_minutes_to_hhmm(int(ev["time_minutes"]))
            )
            feed.append(
                {
                    "city": city,
                    "location": ev["location"],
                    "event": ev["event"],
                    "time": _minutes_to_hhmm(int(ev["time_minutes"])),
                    "source": "Verified News" if verified else "Unverified",
                    "verified": verified,
                    "text": text,
                    "lat": float(ev.get("lat")) if ev.get("lat") is not None else None,
                    "lng": float(ev.get("lng")) if ev.get("lng") is not None else None,
                }
            )

        # Add a small number of city-wide non-event chatter posts (mostly unverified)
        if (abs(hash((seed, city, "chatter", minutes_now))) % 100) < 35:
            verified = bool((abs(hash((seed, city, "chatter_v"))) % 100) < 15)
            feed.append(
                {
                    "city": city,
                    "location": "City Center",
                    "event": "Crowd update",
                    "time": _minutes_to_hhmm(minutes_now),
                    "source": "Verified News" if verified else "Public",
                    "verified": verified,
                    "text": f"Crowd reported in {city} city center.",
                    "lat": float(cfg["center"][0]),
                    "lng": float(cfg["center"][1]),
                }
            )

    # Stable ordering for demo
    feed.sort(key=lambda x: (x["city"], x["time"], x["location"], x["event"]))
    return feed


def detect_events_from_feed(feed: Sequence[Dict]) -> List[Dict]:
    """
    Keyword-based detection. Only returns VERIFIED items.
    Produces normalized event objects:
      {city, location, event, time, source, verified, keywords, type, lat, lng}
    """
    detected: List[Dict] = []
    for post in feed:
        if not post.get("verified", False):
            continue
        text = str(post.get("text", "")).lower()
        keywords = [k for k in KEYWORDS if k in text or k in str(post.get("event", "")).lower()]
        if not keywords:
            continue

        ev_type = _event_type_from_keywords(keywords, post.get("event", ""))
        detected.append(
            {
                "city": post.get("city"),
                "location": post.get("location"),
                "event": post.get("event"),
                "time": post.get("time"),
                "source": post.get("source"),
                "verified": True,
                "keywords": keywords,
                "type": ev_type,
                "lat": post.get("lat"),
                "lng": post.get("lng"),
            }
        )

    # Deduplicate by city+location+time+event
    seen = set()
    unique: List[Dict] = []
    for e in detected:
        key = (e.get("city"), e.get("location"), e.get("time"), e.get("event"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(e)

    unique.sort(key=lambda x: (x.get("city") or "", x.get("time") or "", x.get("location") or ""))
    return unique


def _event_type_from_keywords(keywords: List[str], event_name: str) -> str:
    name = str(event_name).lower()
    if "protest" in keywords:
        return "protest"
    if "concert" in keywords or "concert" in name:
        return "concert"
    if "festival" in keywords or "festival" in name:
        return "festival"
    if "match" in keywords or "match" in name or "ipl" in name or "cricket" in name:
        return "sports"
    if "crowd" in keywords:
        return "crowd"
    return "event"


def _minutes_to_hhmm(minutes: int) -> str:
    h = (int(minutes) // 60) % 24
    m = int(minutes) % 60
    return f"{h:02d}:{m:02d}"

