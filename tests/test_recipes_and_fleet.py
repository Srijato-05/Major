import time
from types import SimpleNamespace
import pytest

from src.sorting.recipe_manager import RecipeManager, RECIPES
from src.sorting.pneumatic_scheduler import PneumaticActuatorScheduler, ItemState
from src.simulation.fleet_manager import FacilityFleetManager


def _make_dummy_sim(speed_mps=2.5, pulse_ms=20.0, tp_kg_hr=5200.0, purity=98.7, annex=12, ejected=44):
    speeds = []
    sim = SimpleNamespace(
        inference_engine=SimpleNamespace(class_thresholds={}),
        pneumatic_scheduler=SimpleNamespace(
            pulse_duration_ms=pulse_ms,
            get_stats=lambda: {"total_ejected": ejected},
        ),
        telemetry=SimpleNamespace(
            get_dashboard_metrics=lambda: {
                "instant_throughput_kg_hr": tp_kg_hr,
                "overall_purity_pct": purity,
                "annex_vii_mandatory_extractions": annex,
            }
        ),
        kinematics=SimpleNamespace(speed_mps=speed_mps),
        set_belt_speed=lambda v: speeds.append(v),
    )
    return sim, speeds


@pytest.mark.parametrize("recipe_id", list(RECIPES.keys()))
def test_all_5_presets_apply_valid_parameters(recipe_id):
    mgr = RecipeManager()
    sim, speeds = _make_dummy_sim()
    res = mgr.apply_recipe(recipe_id, sim)
    assert res["active_recipe_id"] == recipe_id
    cfg = res["active_recipe"]

    assert 1.0 <= cfg["belt_speed_mps"] <= 4.0
    assert cfg["pulse_duration_ms"] > 0.0
    assert speeds[-1] == cfg["belt_speed_mps"]
    assert sim.pneumatic_scheduler.pulse_duration_ms == cfg["pulse_duration_ms"]
    for cid in range(1, 7):
        t = sim.inference_engine.class_thresholds[cid]
        assert 0.0 < t < 1.0


def test_unknown_recipe_raises_key_error():
    mgr = RecipeManager()
    sim, _ = _make_dummy_sim()
    with pytest.raises(KeyError):
        mgr.apply_recipe("RCP-DOES-NOT-EXIST", sim)


def test_recipe_overrides_do_not_mutate_base_preset():
    mgr = RecipeManager()
    sim, _ = _make_dummy_sim()
    orig_speed = RECIPES["RCP-8842-REV3"]["belt_speed_mps"]
    orig_thresh1 = RECIPES["RCP-8842-REV3"]["class_thresholds"][1]

    res = mgr.apply_recipe(
        "RCP-8842-REV3",
        sim,
        overrides={
            "belt_speed_mps": 3.2,
            "pulse_duration_ms": 26.5,
            "batch_manifest": "#CUSTOM-999",
            "class_thresholds": {1: 0.77},
        },
    )
    assert res["active_recipe"]["belt_speed_mps"] == 3.2
    assert res["active_recipe"]["pulse_duration_ms"] == 26.5
    assert res["active_recipe"]["batch_manifest"] == "#CUSTOM-999"
    assert sim.inference_engine.class_thresholds[1] == 0.77

    # Base preset remains untouched
    assert RECIPES["RCP-8842-REV3"]["belt_speed_mps"] == orig_speed
    assert RECIPES["RCP-8842-REV3"]["class_thresholds"][1] == orig_thresh1


def test_pneumatic_scheduler_uses_default_pulse_and_reports_stats():
    sched = PneumaticActuatorScheduler(
        ejection_line_x_mm=1200.0,
        actuation_lag_ms=2.0,
        solenoid_pitch_mm=15.625,
        total_nozzles=64,
        speed_mps=2.5,
    )
    sched.pulse_duration_ms = 24.0
    now_ns = time.monotonic_ns()

    # Frame 1 -> DETECTED
    p1 = sched.update_and_schedule(
        track_id=101, class_id=3, x_w_mm=400.0, y_w_mm=500.0, target_bin="BIN_BATTERY_ISOLATION", now_ns=now_ns
    )
    assert p1 is None

    # Frame 2 -> TRACKED -> IN_TRANSIT with pulse_duration_ms inherited from self.pulse_duration_ms
    p2 = sched.update_and_schedule(
        track_id=101, class_id=3, x_w_mm=450.0, y_w_mm=500.0, target_bin="BIN_BATTERY_ISOLATION", now_ns=now_ns + 1_000_000
    )
    assert p2 is not None
    assert p2.pulse_duration_ms == 24.0
    assert sched.items[101].state == ItemState.IN_TRANSIT

    stats_before = sched.get_stats()
    assert stats_before["total_scheduled"] == 1
    assert stats_before["active_items"] == 1
    assert stats_before["pulse_duration_ms"] == 24.0

    # Pop due pulses far in future
    due = sched.pop_due_pulses(now_ns=p2.t_fire_ns + 1_000_000)
    assert len(due) == 1
    stats_after = sched.get_stats()
    assert stats_after["total_fired"] == 1
    assert stats_after["total_ejected"] == 1
    assert stats_after["active_items"] == 0


def test_fleet_manager_ring_buffer_and_zero_throughput_fallback():
    fleet = FacilityFleetManager(max_events=4)
    for i in range(6):
        fleet.record_event("Cell 04-B", f"Event #{i}")
    sim, _ = _make_dummy_sim(tp_kg_hr=0.0, purity=100.0, annex=0, ejected=0)

    status = fleet.get_fleet_status(sim)
    assert len(status["incidents"]) == 4
    assert status["incidents"][0]["message"] == "Event #5"
    assert status["cell_04b"]["throughput_t_hr"] == 0.0
    # Fallback display throughput prevents zeroed upstream cascade when idle
    assert status["plant_throughput_t_hr"] > 0.0

