import csv
import os
import cv2
import base64
import json
import asyncio
import tempfile
import torch
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request, Body
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from typing import Dict, Any, Optional, List

from src.simulation.digital_twin import ConveyorDigitalTwinSimulator
from src.simulation.fleet_manager import FacilityFleetManager
from src.sorting.recipe_manager import RecipeManager
from src.utils.config_loader import CONFIG, get_project_root

app = FastAPI(title="Adaptive Multi-Modal AI E-Waste Sorting Simulation")

root_path = get_project_root()
static_dir = os.path.join(root_path, "src", "ui", "static")
templates_dir = os.path.join(root_path, "src", "ui", "templates")

app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# Lazy-initialized singleton simulator + managers
_simulator: Optional[ConveyorDigitalTwinSimulator] = None
recipe_manager = RecipeManager()
fleet_manager = FacilityFleetManager()


def get_simulator() -> ConveyorDigitalTwinSimulator:
    global _simulator
    if _simulator is None:
        _simulator = ConveyorDigitalTwinSimulator()
    return _simulator


def _get_runtime_device_info() -> Dict[str, Any]:
    """Detects live compute device and active model configuration for the dashboard."""
    is_cuda = bool(torch.cuda.is_available())
    if is_cuda:
        try:
            dev_name = torch.cuda.get_device_name(0)
        except Exception:
            dev_name = "CUDA GPU"
        short_name = dev_name.replace("NVIDIA GeForce ", "").strip()
        label = f"{dev_name} CUDA ON"
    else:
        short_name = "CPU"
        label = "CPU MODE ACTIVE"

    cfg_model = CONFIG.get("model", {})
    return {
        "label": label,
        "short_name": short_name,
        "is_cuda": is_cuda,
        "architecture": cfg_model.get("architecture", "fpn_mit_b2"),
        "img_size": int(cfg_model.get("img_size", 512)),
    }


def _render_page(request: Request, template_name: str, active_page: str, page_num: int):
    return templates.TemplateResponse(
        template_name,
        {
            "request": request,
            "device_info": _get_runtime_device_info(),
            "active_page": active_page,
            "page_num": page_num,
            "config": CONFIG,
        },
    )


def _process_video_upload(contents: bytes, filename: str) -> Dict[str, Any]:
    """Samples up to 10 evenly spaced frames from an uploaded video and processes them."""
    ext = os.path.splitext(filename or "")[1].lower() or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return {"success": False, "error": "Unable to decode uploaded video stream."}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indices: List[int] = []
        if total_frames > 0:
            n_samples = min(10, total_frames)
            sample_indices = sorted(set(int(round(i)) for i in np.linspace(0, total_frames - 1, n_samples)))

        sampled_frames: List[np.ndarray] = []
        if sample_indices:
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    sampled_frames.append(frame)
        else:
            idx = 0
            while len(sampled_frames) < 10:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % 3 == 0:
                    sampled_frames.append(frame)
                idx += 1
        cap.release()

        if not sampled_frames:
            return {"success": False, "error": "Uploaded video contained no readable frames."}

        sim = get_simulator()
        best_res = None
        best_det_count = -1
        total_detections = 0
        all_sorted: List[Dict[str, Any]] = []

        for frame in sampled_frames:
            res = sim.process_frame(frame)
            dets = len(res.get("active_tracklets", []))
            total_detections += dets
            all_sorted.extend(res.get("newly_sorted", []))
            if dets >= best_det_count:
                best_det_count = dets
                best_res = res

        annotated_frame = best_res["annotated_frame"]
        _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "success": True,
            "is_video": True,
            "frames_processed": len(sampled_frames),
            "filename": filename,
            "annotated_base64": frame_b64,
            "num_detections": total_detections,
            "sorted_items": all_sorted,
            "telemetry": best_res.get("telemetry", {}),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return _render_page(request, "live_operations.html", "live", 1)


@app.get("/live", response_class=HTMLResponse)
async def page_live(request: Request):
    return _render_page(request, "live_operations.html", "live", 1)


@app.get("/analytics", response_class=HTMLResponse)
async def page_analytics(request: Request):
    return _render_page(request, "analytics.html", "analytics", 2)


@app.get("/model-lab", response_class=HTMLResponse)
async def page_model_lab(request: Request):
    return _render_page(request, "model_lab.html", "model-lab", 3)


@app.get("/inspector", response_class=HTMLResponse)
async def page_inspector(request: Request):
    return _render_page(request, "media_inspector.html", "inspector", 4)


@app.get("/compliance", response_class=HTMLResponse)
async def page_compliance(request: Request):
    return _render_page(request, "system_compliance.html", "compliance", 5)


@app.get("/recipes", response_class=HTMLResponse)
async def page_recipes(request: Request):
    return _render_page(request, "batch_recipe.html", "recipes", 6)


@app.get("/fleet", response_class=HTMLResponse)
async def page_fleet(request: Request):
    return _render_page(request, "facility_fleet.html", "fleet", 7)


@app.get("/api/benchmarks")
async def get_benchmarks():
    """Returns real held-out test metrics and epoch training history from checkpoints/."""
    report_path = os.path.join(root_path, "models", "checkpoints", "test_benchmark_report.json")
    hist_path = os.path.join(root_path, "models", "checkpoints", "training_history.csv")

    benchmark_report = None
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            benchmark_report = json.load(f)

    training_history: List[Dict[str, Any]] = []
    if os.path.exists(hist_path):
        with open(hist_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                training_history.append(row)

    return {
        "benchmark_report": benchmark_report,
        "training_history": training_history,
        "device_info": _get_runtime_device_info(),
    }


@app.get("/api/config")
async def get_config():
    """Returns taxonomy, model, conveyor, camera, and homography system configuration."""
    return {
        "taxonomy": CONFIG.get("taxonomy", {}),
        "model": CONFIG.get("model", {}),
        "conveyor": CONFIG.get("conveyor", {}),
        "camera": CONFIG.get("camera", {}),
        "homography": CONFIG.get("homography", {}),
    }


@app.get("/api/recipes")
async def api_get_recipes():
    return recipe_manager.get_status()


@app.post("/api/recipes/apply")
async def api_apply_recipe(payload: Dict[str, Any] = Body(...)):
    recipe_id = str(payload.get("recipe_id", recipe_manager.active_recipe_id))
    overrides = payload.get("overrides")
    status = recipe_manager.apply_recipe(recipe_id, get_simulator(), overrides=overrides)
    fleet_manager.record_event(
        "Cell 04-B",
        f"Applied recipe {recipe_id} ({status['active_recipe']['name']}, speed={status['active_recipe']['belt_speed_mps']} m/s, pulse={status['active_recipe']['pulse_duration_ms']} ms).",
        level="info",
    )
    return {"success": True, **status}


@app.post("/api/recipes/reset")
async def api_reset_recipes():
    status = recipe_manager.reset_defaults(get_simulator())
    fleet_manager.record_event("Cell 04-B", "Reset sorting recipe thresholds to calibrated defaults.", level="info")
    return {"success": True, **status}


@app.get("/api/fleet")
async def api_get_fleet():
    return fleet_manager.get_fleet_status(get_simulator(), active_recipe=recipe_manager.active_recipe)

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    Real-Time WebSocket stream delivering live processed conveyor frames
    and industrial telemetry KPIs at ~25-30 FPS to the dashboard.
    """
    await websocket.accept()
    sim = get_simulator()
    print("WebSocket client connected.")

    try:
        while True:
            # Check for client commands without blocking
            try:
                msg_text = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                cmd = json.loads(msg_text)
                if cmd.get("action") == "set_speed":
                    new_speed = float(cmd.get("speed_mps", 2.5))
                    sim.set_belt_speed(new_speed)
                    print(f"Updated belt speed to: {new_speed} m/s")
                elif cmd.get("action") == "set_confidence":
                    new_conf = float(cmd.get("conf_threshold", 0.35))
                    sim.inference_engine.conf_threshold = new_conf
                    print(f"Updated confidence threshold to: {new_conf}")
            except asyncio.TimeoutError:
                pass

            # Step simulation in background thread so event loop and commands stay 100% responsive
            step_result = await asyncio.to_thread(sim.step_simulation)
            annotated_frame = step_result["annotated_frame"]

            # Encode frame to JPEG base64 for real-time web streaming
            def encode_jpeg(img):
                _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                return base64.b64encode(buf).decode("utf-8")

            frame_b64 = await asyncio.to_thread(encode_jpeg, annotated_frame)

            # Payload delivery
            payload = {
                "frame_base64": frame_b64,
                "latency_ms": step_result["latency_ms"],
                "fps": step_result["telemetry"].get("fps", 0),
                "active_tracklets": step_result["active_tracklets"],
                "newly_sorted": step_result["newly_sorted"],
                "sorted_history": step_result.get("sorted_history", []),
                "telemetry": step_result["telemetry"],
                "accuracy_metrics": step_result.get("accuracy_metrics", {}),
                "pneumatic_stats": step_result.get("pneumatic_stats", {}),
                "pneumatic_pulses": step_result.get("pneumatic_pulses", []),
                "device_info": _get_runtime_device_info(),
            }

            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.01)

    except WebSocketDisconnect:
        print("WebSocket client disconnected cleanly.")
    except Exception as e:
        print(f"WebSocket session ended: {e}")

def _process_image_upload(contents: bytes, filename: str) -> Dict[str, Any]:
    """Decodes an uploaded image, processes it via the simulator, and returns JPEG base64 + metrics."""
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"success": False, "error": "Invalid image or video format."}

    sim = get_simulator()
    res = sim.process_frame(frame)
    annotated_frame = res["annotated_frame"]

    _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    frame_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "success": True,
        "is_video": False,
        "frames_processed": 1,
        "filename": filename,
        "annotated_base64": frame_b64,
        "num_detections": len(res.get("active_tracklets", [])),
        "sorted_items": res.get("newly_sorted", []),
        "telemetry": res.get("telemetry", {}),
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Handles user upload of custom images or videos (.mp4/.avi/.mov/.mkv), executes full AI segmentation,
    ByteTrack tracking, and returns annotated media + sorted item manifest.
    """
    try:
        contents = await file.read()
        filename = file.filename or "upload"
        ext = os.path.splitext(filename)[1].lower()
        is_video = (ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}) or (
            bool(file.content_type) and file.content_type.startswith("video/")
        )

        if is_video:
            return await asyncio.to_thread(_process_video_upload, contents, filename)
        return await asyncio.to_thread(_process_image_upload, contents, filename)
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.ui.app:app", host="127.0.0.1", port=8000, reload=False)
