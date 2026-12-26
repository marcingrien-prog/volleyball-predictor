"""
Zero-dependency Bio-Logistics & Travel Distance Calculator for PlusLiga (2008-2027) + CEV Cups.
Reads research/stage9_novel_models/data/arena_travel_matrix.json.

Handles historical venue relocations automatically:
  - pl_m_cuprum_stilon_gorzow: Lubin (2014-24) -> Gorzów Wielkopolski (2024-27)
  - pl_m_barkom_kazany_lwow: Kraków (2022-23) -> Wieluń (2023-24) -> Tarnów (2024-26) -> Jastrzębie-Zdrój (2026-27)
  - pl_m_azs_olsztyn: Iława (2021-23 renovation) -> Hala Urania Olsztyn (all other seasons)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

MATRIX_PATH = Path(__file__).resolve().parent / "data" / "arena_travel_matrix.json"
MATRIX_PATH_IT = Path(__file__).resolve().parent / "data" / "arena_travel_matrix_it.json"
MATRIX_PATH_IT_W = Path(__file__).resolve().parent / "data" / "arena_travel_matrix_it_w.json"
MATRIX_PATH_PL_W = Path(__file__).resolve().parent / "data" / "arena_travel_matrix_pl_w.json"

_MATRIX_BY_LEAGUE = {
    "PL_M": MATRIX_PATH,
    "IT_M": MATRIX_PATH_IT,
    "IT_W": MATRIX_PATH_IT_W,
    "PL_W": MATRIX_PATH_PL_W,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class PlusLigaTravelLogistics:
    def __init__(self, matrix_path: Optional[Path] = None, league_id: str = "PL_M") -> None:
        self.league_id = str(league_id)
        if matrix_path is None:
            resolved_path = _MATRIX_BY_LEAGUE.get(self.league_id, MATRIX_PATH)
        else:
            resolved_path = Path(matrix_path)

        if resolved_path.exists():
            raw = json.loads(resolved_path.read_text(encoding="utf-8"))
        else:
            raw = {}

        self.meta: Dict[str, Any] = raw.get("metadata", {})
        self.clubs: Dict[str, Dict[str, Any]] = raw.get("clubs", {})
        self.cev_venues: Dict[str, Dict[str, Any]] = raw.get("cev_venues_2026_27", {})
        self.neutral_venues: Dict[str, Dict[str, Any]] = raw.get("neutral_venues", {})
        dm = self.meta.get("distance_model", {})
        self.road_circuity = float(dm.get("domestic_road_circuity_factor", 1.24))
        self.coach_speed = float(dm.get("domestic_coach_avg_speed_kmh", 74.0))
        self.coach_buffer_h = float(dm.get("domestic_boarding_buffer_h", 0.5))
        self.flight_thresh = float(dm.get("international_flight_threshold_km", 650.0))
        self.flight_speed = float(dm.get("flight_cruise_speed_kmh", 750.0))
        self.flight_overhead_h = float(dm.get("flight_airport_overhead_h", 3.25))

    def get_club_coords(self, club_id: str, season: Optional[str] = None) -> Optional[Tuple[float, float]]:
        info = self.clubs.get(club_id)
        if not info:
            return None
        if season:
            for hv in info.get("historical_venues", []):
                if season in hv.get("seasons", []):
                    return float(hv["lat"]), float(hv["lon"])
        return float(info["lat"]), float(info["lon"])

    def get_club_capacity(self, club_id: str, venue_name: Optional[str] = None) -> Optional[int]:
        info = self.clubs.get(club_id)
        if not info:
            return None
        if venue_name:
            sec = info.get("secondary_arena")
            if isinstance(sec, dict) and sec.get("arena_name") and sec.get("capacity"):
                if str(sec["arena_name"]).lower() in str(venue_name).lower():
                    return int(sec["capacity"])
        return int(info["capacity"]) if info.get("capacity") is not None else None

    def get_club_altitude(self, club_id: str) -> float:
        info = self.clubs.get(club_id)
        if not info or info.get("altitude_m") is None:
            return 100.0
        try:
            return float(info["altitude_m"])
        except (TypeError, ValueError):
            return 100.0

    def domestic_travel(
        self, from_club_id: str, to_club_id: str, season: Optional[str] = None
    ) -> Dict[str, float]:
        """Return great_circle_km, est_road_km, est_travel_hours (coach or high-speed rail/flight >550km)."""
        if from_club_id == to_club_id:
            return {"great_circle_km": 0.0, "est_road_km": 0.0, "est_travel_hours": 0.0}
        c1 = self.get_club_coords(from_club_id, season=season)
        c2 = self.get_club_coords(to_club_id, season=season)
        if not c1 or not c2:
            return {"great_circle_km": float("nan"), "est_road_km": float("nan"), "est_travel_hours": float("nan")}
        gc = haversine_km(c1[0], c1[1], c2[0], c2[1])
        road_km = gc * self.road_circuity
        if road_km <= 5.0:
            hours = 0.25
        else:
            coach_h = (road_km / self.coach_speed) + self.coach_buffer_h
            # For long domestic corridors (>550 km), Italian Frecciarossa / domestic flights cap transit time
            if road_km > 550.0:
                rail_h = (road_km / 145.0) + 1.25
                hours = min(coach_h, rail_h)
            else:
                hours = coach_h
        return {
            "great_circle_km": round(gc, 1),
            "est_road_km": round(road_km, 1),
            "est_travel_hours": round(hours, 2),
        }

    def cev_away_travel(self, club_id: str, opponent_norm: str) -> Dict[str, float]:
        """Return one-way & round-trip distance (km) and travel hours for a CEV away match."""
        c1 = self.get_club_coords(club_id, season="2026-27")
        v2 = self.cev_venues.get(opponent_norm.strip().lower())
        if not c1 or not v2:
            return {"one_way_km": float("nan"), "round_trip_km": float("nan"), "one_way_hours": float("nan"), "tz_shift_h": 0.0}
        gc = haversine_km(c1[0], c1[1], float(v2["lat"]), float(v2["lon"]))
        if gc >= self.flight_thresh:
            hours = (gc / self.flight_speed) + self.flight_overhead_h
            dist = gc
        else:
            dist = gc * self.road_circuity
            hours = (dist / self.coach_speed) + self.coach_buffer_h
        return {
            "one_way_km": round(dist, 1),
            "round_trip_km": round(dist * 2.0, 1),
            "one_way_hours": round(hours, 2),
            "tz_shift_h": float(v2.get("timezone_offset_vs_cet_h", 0.0)),
        }
