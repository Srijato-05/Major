import os
import re
import tempfile
import cv2
import numpy as np
import pytest

import src.ui.app as ui_app


class _DummySimulator:
    def process_frame(self, frame):
        return {
            "annotated_frame": frame,
            "active_tracklets": [{"track_id": 1}],
            "newly_sorted": [],
            "telemetry": {"overall_purity_pct": 100.0},
        }


@pytest.fixture(autouse=True)
def _mock_simulator(monkeypatch):
    monkeypatch.setattr(ui_app, "get_simulator", lambda: _DummySimulator())


@pytest.mark.parametrize(
    "template_name,page_key,page_num,expected_hooks",
    [
        ("live_operations.html", "live", 1, ["stream-canvas", "nozzle-bar", "kpi-throughput", "inspection-tbody"]),
        ("analytics.html", "analytics", 2, ["btn-export-csv", "btn-export-json", "an-latency-val"]),
        ("model_lab.html", "model-lab", 3, ["lab-miou", "lab-oa", "lab-mf1"]),
        ("media_inspector.html", "inspector", 4, ["dropzone", "file-input", "inspector-orig-img", "inspector-pred-img"]),
        ("system_compliance.html", "compliance", 5, ["nozzle-matrix", "pressure-val"]),
        ("batch_recipe.html", "recipes", 6, ["active-recipe-title", "data-recipe-card"]),
        ("facility_fleet.html", "fleet", 7, ["Facility Fleet Overview", "Open Cockpit"]),
    ],
)
def test_all_7_pages_render_cleanly(template_name, page_key, page_num, expected_hooks):
    html = ui_app.templates.get_template(template_name).render(
        {
            "request": {},
            "device_info": ui_app._get_runtime_device_info(),
            "active_page": page_key,
            "page_num": page_num,
            "config": ui_app.CONFIG,
        }
    )
    assert f"0{page_num}/07" in html
    assert f"Page {page_num} of 7" in html
    assert 'id="device-badge"' in html
    assert 'id="model-badge"' in html
    assert 'id="nav-menu-btn"' in html
    assert 'id="nav-menu-panel"' in html
    assert "spectra_app.js" in html
    assert re.search(r"grid-cols-(16|32|64)", html) is None
    if page_key == "inspector":
        assert "lh3.googleusercontent.com" not in html
    for hook in expected_hooks:
        assert hook in html
    # Financial exclusions check
    assert "Net Economic Rate" not in html
    assert "Gross Commodity Revenue" not in html
    assert "$148,220" not in html


def test_recipe_manager_apply_and_reset():
    from types import SimpleNamespace
    from src.sorting.recipe_manager import RecipeManager

    applied_speed = []
    dummy_sim = SimpleNamespace(
        inference_engine=SimpleNamespace(class_thresholds={}),
        pneumatic_scheduler=SimpleNamespace(pulse_duration_ms=20.0),
        set_belt_speed=lambda v: applied_speed.append(v),
    )

    mgr = RecipeManager()
    res = mgr.apply_recipe("RCP-9210-REV4", dummy_sim)
    assert res["active_recipe_id"] == "RCP-9210-REV4"
    assert dummy_sim.pneumatic_scheduler.pulse_duration_ms == 24.0
    assert dummy_sim.inference_engine.class_thresholds[3] == 0.25
    assert applied_speed[-1] == 2.0

    reset_res = mgr.reset_defaults(dummy_sim)
    assert reset_res["active_recipe_id"] == "RCP-3308-REV1"
    assert applied_speed[-1] == 2.5


def test_fleet_manager_status():
    from types import SimpleNamespace
    from src.simulation.fleet_manager import FacilityFleetManager

    dummy_sim = SimpleNamespace(
        telemetry=SimpleNamespace(
            get_dashboard_metrics=lambda: {
                "instant_throughput_kg_hr": 5200.0,
                "overall_purity_pct": 98.7,
                "annex_vii_mandatory_extractions": 12,
            }
        ),
        pneumatic_scheduler=SimpleNamespace(get_stats=lambda: {"total_ejected": 44}),
        kinematics=SimpleNamespace(speed_mps=2.6),
    )
    fleet = FacilityFleetManager()
    fleet.record_event("Cell 04-B", "Test Annex VII pulse")
    status = fleet.get_fleet_status(dummy_sim)
    assert status["active_lines"] == 5
    assert status["cell_04b"]["throughput_t_hr"] == 5.2
    assert status["cell_04b"]["total_ejected"] == 44
    assert len(status["incidents"]) >= 4


def test_random_scale_crop_and_lovasz_loss():
    import torch
    from src.data.augmentations import IndustrialMultimodalAugmentation
    from src.models.composite_loss import CompositeSegmentationLoss

    aug = IndustrialMultimodalAugmentation(
        blur_prob=0.0, glare_prob=0.0, dust_prob=0.0, cutout_prob=0.0, scale_crop_prob=1.0
    )
    img = np.random.randint(0, 255, (128, 128, 4), dtype=np.uint8)
    mask = np.random.randint(0, 7, (128, 128), dtype=np.uint8)
    res = aug(img, mask)
    assert res["image"].shape == (128, 128, 4)
    assert res["mask"].shape == (128, 128)

    crit = CompositeSegmentationLoss(num_classes=7, focal_gamma=2.0, lambda_lovasz=0.5)
    logits = torch.randn(2, 7, 64, 64, requires_grad=True)
    targets = torch.randint(0, 7, (2, 64, 64))
    losses = crit(logits, targets)
    assert "loss_lovasz" in losses
    losses["loss_total"].backward()
    assert logits.grad is not None


def test_api_upload_image_png():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (180, 180), (40, 140, 60), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    data = ui_app._process_image_upload(buf.tobytes(), "synthetic_board.png")
    assert data["success"] is True
    assert data["is_video"] is False
    assert data["frames_processed"] == 1
    assert data["num_detections"] == 1
    assert isinstance(data["annotated_base64"], str) and len(data["annotated_base64"]) > 100


def test_api_upload_video_mp4():
    fd, vid_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (256, 256))
        if not writer.isOpened():
            os.remove(vid_path)
            fd, vid_path = tempfile.mkstemp(suffix=".avi")
            os.close(fd)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (256, 256))
        assert writer.isOpened()

        for f_idx in range(6):
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            x = 20 + f_idx * 15
            cv2.rectangle(frame, (x, 60), (x + 80, 160), (60, 160, 90), -1)
            writer.write(frame)
        writer.release()

        with open(vid_path, "rb") as f:
            video_bytes = f.read()

        fname = os.path.basename(vid_path)
        data = ui_app._process_video_upload(video_bytes, fname)
        assert data["success"] is True
        assert data["is_video"] is True
        assert data["frames_processed"] >= 1
        assert isinstance(data["annotated_base64"], str) and len(data["annotated_base64"]) > 100
    finally:
        if os.path.exists(vid_path):
            os.remove(vid_path)


def test_corrupt_image_and_video_uploads_fail_gracefully():
    bad_img = ui_app._process_image_upload(b"not-a-valid-image", "broken.png")
    assert bad_img["success"] is False
    assert "error" in bad_img

    bad_vid = ui_app._process_video_upload(b"not-a-valid-video-stream", "broken.mp4")
    assert bad_vid["success"] is False
    assert "error" in bad_vid
