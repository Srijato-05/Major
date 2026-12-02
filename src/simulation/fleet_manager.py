import time
from collections import deque
from typing import Any, Dict, List


class FacilityFleetManager:
    """
    Synchronizes multi-line facility overview telemetry (Lines 01-03, Cell 04-A,
    live Optical Cell 04-B, and Discharge Hopper) and maintains a live incident ticker.
    """

    def __init__(self, max_events: int = 25):
        self.events = deque(maxlen=max_events)
        self.record_event("Cell 04-B", "Optical SWIR cell initialized (FPN MiT-B2 512px, 64 nozzles armed).", level="info")
        self.record_event("Line 01", "Pre-Shredder torque load nominal across 1200HP shear drive.", level="info")
        self.record_event("Line 02", "Vibro screen harmonics nominal at 42.1 Hz (20-50 mm sizing).", level="info")

    def record_event(self, source: str, message: str, level: str = "info") -> Dict[str, str]:
        evt = {
            "timestamp": time.strftime("%H:%M:%S"),
            "source": source,
            "message": message,
            "level": level,
        }
        self.events.appendleft(evt)
        return evt

    def get_fleet_status(self, simulator: Any, active_recipe: Dict[str, Any] = None) -> Dict[str, Any]:
        telem = simulator.telemetry.get_dashboard_metrics() if simulator is not None else {}
        pstats = simulator.pneumatic_scheduler.get_stats() if simulator is not None else {}
        speed_mps = float(getattr(simulator.kinematics, "speed_mps", 2.5)) if simulator is not None else 2.5

        cell_kg_hr = float(telem.get("instant_throughput_kg_hr", 0.0))
        cell_t_hr = round(cell_kg_hr / 1000.0, 2)
        display_cell_t_hr = cell_t_hr if cell_t_hr > 0 else 4.82

        lines: List[Dict[str, Any]] = [
            {
                "id": "LINE-01",
                "name": "Pre-Shredder (Heavy Shear)",
                "throughput_t_hr": round(display_cell_t_hr * 4.65, 2),
                "load_pct": 74,
                "uptime_pct": 98.2,
                "status": "RUNNING",
            },
            {
                "id": "LINE-02",
                "name": "Vibro Screen (20-50mm)",
                "throughput_t_hr": round(display_cell_t_hr * 4.10, 2),
                "load_pct": 68,
                "uptime_pct": 94.5,
                "status": "RUNNING",
            },
            {
                "id": "LINE-03",
                "name": "Eddy Magnetic Separator",
                "throughput_t_hr": round(display_cell_t_hr * 3.85, 2),
                "load_pct": 64,
                "uptime_pct": 99.8,
                "status": "RUNNING",
            },
            {
                "id": "CELL-04A",
                "name": "Cell 04-A Coarse Optical",
                "throughput_t_hr": round(display_cell_t_hr * 0.65, 2),
                "load_pct": 58,
                "uptime_pct": 97.4,
                "status": "RUNNING",
            },
            {
                "id": "CELL-04B",
                "name": "Cell 04-B Optical SWIR (Live AI)",
                "throughput_t_hr": cell_t_hr,
                "speed_mps": round(speed_mps, 2),
                "purity_pct": float(telem.get("overall_purity_pct", 100.0)),
                "annex_vii_count": int(telem.get("annex_vii_mandatory_extractions", 0)),
                "valves_armed": 64,
                "total_ejected": int(pstats.get("total_ejected", 0)),
                "uptime_pct": 99.9,
                "status": "ACTIVE COCKPIT",
            },
        ]

        total_t_hr = round(display_cell_t_hr * 3.82, 2)
        return {
            "site_id": "BE-ANR-04",
            "active_lines": len(lines),
            "total_lines": len(lines),
            "plant_throughput_t_hr": total_t_hr,
            "cell_04b": lines[-1],
            "lines": lines,
            "active_recipe_id": (active_recipe or {}).get("id", "RCP-8842-REV3"),
            "incidents": list(self.events),
        }

