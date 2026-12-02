from copy import deepcopy
from typing import Any, Dict, List, Optional
from src.utils.config_loader import CONFIG


DEFAULT_CALIBRATED_THRESHOLDS = {
    int(k): float(v)
    for k, v in CONFIG.get("model", {}).get(
        "class_thresholds",
        {1: 0.68, 2: 0.54, 3: 0.36, 4: 0.55, 5: 0.32, 6: 0.59},
    ).items()
}


RECIPES: Dict[str, Dict[str, Any]] = {
    "RCP-8842-REV3": {
        "id": "RCP-8842-REV3",
        "name": "Telecom & Server Blades",
        "category": "CRM Gold & REE Polarized",
        "belt_speed_mps": 2.4,
        "pulse_duration_ms": 16.0,
        "target_purity_sla": 98.4,
        "batch_manifest": "#MNF-2025-04812",
        "class_thresholds": {1: 0.58, 2: 0.48, 3: 0.30, 4: 0.55, 5: 0.42, 6: 0.55},
    },
    "RCP-7104-REV1": {
        "id": "RCP-7104-REV1",
        "name": "Small Domestic & Power Tools",
        "category": "Heavy Copper & Al/Fe Recovery",
        "belt_speed_mps": 2.8,
        "pulse_duration_ms": 22.0,
        "target_purity_sla": 96.5,
        "batch_manifest": "#MNF-2025-04819",
        "class_thresholds": {1: 0.68, 2: 0.58, 3: 0.35, 4: 0.55, 5: 0.28, 6: 0.46},
    },
    "RCP-9210-REV4": {
        "id": "RCP-9210-REV4",
        "name": "EV & Mobility Battery Shred",
        "category": "Strict Annex VII Safety Isolation",
        "belt_speed_mps": 2.0,
        "pulse_duration_ms": 24.0,
        "target_purity_sla": 99.5,
        "batch_manifest": "#MNF-2025-04825",
        "class_thresholds": {1: 0.68, 2: 0.56, 3: 0.25, 4: 0.50, 5: 0.36, 6: 0.58},
    },
    "RCP-5519-REV2": {
        "id": "RCP-5519-REV2",
        "name": "Consumer Displays & Monitors",
        "category": "Display & Backplane Separation",
        "belt_speed_mps": 2.3,
        "pulse_duration_ms": 14.0,
        "target_purity_sla": 96.0,
        "batch_manifest": "#MNF-2025-04831",
        "class_thresholds": {1: 0.65, 2: 0.52, 3: 0.34, 4: 0.48, 5: 0.35, 6: 0.58},
    },
    "RCP-3308-REV1": {
        "id": "RCP-3308-REV1",
        "name": "Office Peripherals & Mixed IT",
        "category": "Balanced BFR Polymer & Mixed WEEE",
        "belt_speed_mps": 2.5,
        "pulse_duration_ms": 18.0,
        "target_purity_sla": 97.0,
        "batch_manifest": "#MNF-2025-04838",
        "class_thresholds": dict(DEFAULT_CALIBRATED_THRESHOLDS),
    },
}


class RecipeManager:
    """Manages sorting batch recipes and applies AI thresholds + pneumatic pulse timing live."""

    def __init__(self):
        self.active_recipe_id: str = "RCP-8842-REV3"
        self.active_recipe: Dict[str, Any] = deepcopy(RECIPES[self.active_recipe_id])

    def list_recipes(self) -> List[Dict[str, Any]]:
        return [deepcopy(r) for r in RECIPES.values()]

    def get_status(self) -> Dict[str, Any]:
        return {
            "active_recipe_id": self.active_recipe_id,
            "active_recipe": deepcopy(self.active_recipe),
            "presets": self.list_recipes(),
        }

    def apply_recipe(
        self,
        recipe_id: str,
        simulator: Any,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if recipe_id not in RECIPES:
            raise KeyError(f"Unknown recipe ID: {recipe_id}")

        cfg = deepcopy(RECIPES[recipe_id])
        if overrides:
            if "belt_speed_mps" in overrides and overrides["belt_speed_mps"] is not None:
                cfg["belt_speed_mps"] = float(overrides["belt_speed_mps"])
            if "pulse_duration_ms" in overrides and overrides["pulse_duration_ms"] is not None:
                cfg["pulse_duration_ms"] = float(overrides["pulse_duration_ms"])
            if "batch_manifest" in overrides and overrides["batch_manifest"]:
                cfg["batch_manifest"] = str(overrides["batch_manifest"])
            if "class_thresholds" in overrides and isinstance(overrides["class_thresholds"], dict):
                for k, v in overrides["class_thresholds"].items():
                    cfg["class_thresholds"][int(k)] = float(v)

        if simulator is not None:
            simulator.inference_engine.class_thresholds = {
                int(k): float(v) for k, v in cfg["class_thresholds"].items()
            }
            simulator.pneumatic_scheduler.pulse_duration_ms = float(cfg["pulse_duration_ms"])
            simulator.set_belt_speed(float(cfg["belt_speed_mps"]))

        self.active_recipe_id = recipe_id
        self.active_recipe = cfg
        return self.get_status()

    def reset_defaults(self, simulator: Any) -> Dict[str, Any]:
        return self.apply_recipe("RCP-3308-REV1", simulator)

