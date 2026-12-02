let isPaused = false;
let ws = null;

const MAX_HISTORY_POINTS = 60;
const throughputHistory = [];
const profitHistory = [];
const latencyHistory = [];
const activeNozzleTimestamps = new Array(64).fill(0);

const CLASS_UI_MAP = [
    { key: "High-Grade PCB", elemId: "c1-metric", mode: "iou" },
    { key: "IC Molds & Chips", elemId: "c2-metric", mode: "iou" },
    { key: "Battery Pack Units", elemId: "c3-metric", mode: "recall" },
    { key: "BFR Polymers", elemId: "c4-metric", mode: "iou" },
    { key: "Metallic Heat Sinks", elemId: "c5-metric", mode: "iou" },
    { key: "Copper Wire Harnesses", elemId: "c6-metric", mode: "iou" },
];

document.addEventListener("DOMContentLoaded", () => {
    initNozzleBar();
    renderAllCharts({});
    initWebSocket();
    initControls();
    initFileUpload();
});

function initNozzleBar() {
    const bar = document.getElementById("nozzle-bar");
    if (!bar) return;
    bar.innerHTML = "";
    for (let i = 0; i < 64; i++) {
        const cell = document.createElement("div");
        cell.className = "nozzle-cell";
        cell.id = `nozzle-cell-${i}`;
        cell.title = `Nozzle #${i}`;
        bar.appendChild(cell);
    }
}

function pushMetricPoint(arr, value) {
    if (typeof value !== "number" || Number.isNaN(value)) return;
    arr.push(value);
    if (arr.length > MAX_HISTORY_POINTS) arr.shift();
}

function drawLineChart(canvasId, values, strokeColor, unit, refLine = null) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle grid lines
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    for (let g = 1; g <= 3; g++) {
        const gy = (h - 24) * (g / 4) + 12;
        ctx.beginPath();
        ctx.moveTo(8, gy);
        ctx.lineTo(w - 8, gy);
        ctx.stroke();
    }

    if (!values.length) {
        ctx.fillStyle = "rgba(156, 163, 175, 0.7)";
        ctx.font = "12px Inter, sans-serif";
        ctx.fillText("Waiting for live stream...", 14, h / 2);
        return;
    }

    const padX = 10;
    const padTop = 22;
    const padBot = 14;
    const plotW = w - padX * 2;
    const plotH = h - padTop - padBot;

    let minV = Math.min(...values);
    let maxV = Math.max(...values);
    if (refLine !== null) {
        minV = Math.min(minV, refLine);
        maxV = Math.max(maxV, refLine);
    }
    if (Math.abs(maxV - minV) < 1e-6) {
        maxV += 1.0;
        minV = Math.max(0, minV - 1.0);
    }
    const span = maxV - minV;

    // Optional reference threshold line
    if (refLine !== null) {
        const refY = padTop + plotH - ((refLine - minV) / span) * plotH;
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
        ctx.beginPath();
        ctx.moveTo(padX, refY);
        ctx.lineTo(w - padX, refY);
        ctx.stroke();
        ctx.restore();
    }

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    values.forEach((v, idx) => {
        const x = values.length === 1 ? padX + plotW : padX + (idx / (values.length - 1)) * plotW;
        const y = padTop + plotH - ((v - minV) / span) * plotH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Fill area under curve
    const lastX = padX + plotW;
    ctx.lineTo(lastX, h - padBot);
    ctx.lineTo(padX, h - padBot);
    ctx.closePath();
    ctx.fillStyle = `${strokeColor}22`;
    ctx.fill();

    // Latest value badge
    const latest = values[values.length - 1];
    ctx.fillStyle = "#f3f4f6";
    ctx.font = "600 12px Inter, sans-serif";
    ctx.fillText(`Now: ${latest.toFixed(1)} ${unit}`, padX, 14);
}

function drawBarChart(canvasId, binScores) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const entries = Object.entries(binScores || {});
    if (!entries.length) {
        ctx.fillStyle = "rgba(156, 163, 175, 0.7)";
        ctx.font = "12px Inter, sans-serif";
        ctx.fillText("Sorting bin purity populates as items sort...", 12, h / 2);
        return;
    }

    const padX = 12;
    const padTop = 18;
    const padBot = 26;
    const plotW = w - padX * 2;
    const plotH = h - padTop - padBot;
    const barGap = 8;
    const barW = Math.max(18, (plotW - barGap * (entries.length - 1)) / entries.length);

    entries.forEach(([binName, pct], idx) => {
        const val = Math.max(0, Math.min(100, Number(pct) || 0));
        const x = padX + idx * (barW + barGap);
        const barH = (val / 100.0) * plotH;
        const y = padTop + plotH - barH;

        ctx.fillStyle = val >= 85 ? "#10b981" : (val >= 70 ? "#00f2fe" : "#f59e0b");
        ctx.fillRect(x, y, barW, barH);

        ctx.fillStyle = "#f3f4f6";
        ctx.font = "600 10px Inter, sans-serif";
        ctx.fillText(`${val.toFixed(0)}%`, x + 2, Math.max(11, y - 4));

        const shortLabel = binName.replace("BIN_", "").replace("_RECOVERY", "").replace("_ISOLATION", "").replace("_DECONTAMINATION", "").slice(0, 8);
        ctx.fillStyle = "#9ca3af";
        ctx.font = "10px Inter, sans-serif";
        ctx.fillText(shortLabel, x, h - 8);
    });
}

function renderAllCharts(telem) {
    drawLineChart("chart-throughput", throughputHistory, "#00f2fe", "kg/h");
    drawLineChart("chart-profit", profitHistory, "#10b981", "€/h");
    drawLineChart("chart-latency", latencyHistory, "#8b5cf6", "ms", 20.0);
    drawBarChart("chart-purity", telem.bin_purity_scores || {});
}

function initWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
    
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        console.log("Telemetry WebSocket connected.");
        document.getElementById("connection-status").textContent = "CONNECTED (LIVE)";
    };

    ws.onmessage = (event) => {
        if (isPaused) return;
        const data = JSON.parse(event.data);
        updateDashboard(data);
    };

    ws.onclose = () => {
        console.log("WebSocket disconnected. Reconnecting in 2s...");
        document.getElementById("connection-status").textContent = "RECONNECTING...";
        setTimeout(initWebSocket, 2000);
    };
}

function updateDashboard(payload) {
    // 1. Update Video Stream Canvas
    if (payload.frame_base64) {
        const streamImg = document.getElementById("stream-canvas");
        streamImg.src = `data:image/jpeg;base64,${payload.frame_base64}`;
    }

    // 2. Update Overlay badges
    if (payload.latency_ms !== undefined) {
        document.getElementById("overlay-latency").textContent = `${payload.latency_ms} ms`;
        document.getElementById("stat-latency").textContent = `${payload.latency_ms} ms`;
    }
    if (payload.fps !== undefined) {
        document.getElementById("overlay-fps").textContent = `${payload.fps} FPS`;
    }

    const telem = payload.telemetry || {};

    // 3. Update Stat KPI Boxes
    if (telem.instant_throughput_tons_hr !== undefined) {
        document.getElementById("stat-throughput").textContent = `${telem.instant_throughput_tons_hr} t/h`;
        document.getElementById("stat-throughput-kg").textContent = `${telem.instant_throughput_kg_hr} kg/h`;
    }
    if (telem.total_items_processed !== undefined) {
        document.getElementById("stat-total-items").textContent = telem.total_items_processed;
        document.getElementById("stat-annex-vii").textContent = `${telem.annex_vii_mandatory_extractions} Annex VII`;
    }
    if (telem.gross_revenue_eur !== undefined) {
        document.getElementById("stat-gross-revenue").textContent = `€${telem.gross_revenue_eur.toFixed(2)}`;
    }
    if (telem.net_profit_eur !== undefined) {
        const netElem = document.getElementById("stat-net-profit");
        netElem.textContent = `€${telem.net_profit_eur.toFixed(2)}`;
        netElem.className = `stat-value ${telem.net_profit_eur >= 0 ? 'positive' : 'danger'}`;
        document.getElementById("stat-net-rate").textContent = `€${telem.net_rate_eur_per_hr.toFixed(2)}/hr`;
    }
    if (telem.energy_consumed_kwh !== undefined) {
        document.getElementById("stat-energy").textContent = `${telem.energy_consumed_kwh.toFixed(3)} kWh`;
        document.getElementById("stat-energy-cost").textContent = `Cost: €${telem.energy_cost_eur.toFixed(2)}`;
    }

    // 4. Update Dynamic AI Perception & 6-Class Accuracy Metrics
    const acc = payload.accuracy_metrics || {};
    if (acc.overall_pixel_accuracy !== undefined) {
        const elOa = document.getElementById("m-oa");
        if (elOa) elOa.textContent = `${(acc.overall_pixel_accuracy * 100).toFixed(2)}%`;
    }
    if (acc.mean_iou !== undefined) {
        const elMiou = document.getElementById("m-miou");
        if (elMiou) elMiou.textContent = `${(acc.mean_iou * 100).toFixed(2)}%`;
    }
    if (acc.mean_f1_score !== undefined) {
        const elMf1 = document.getElementById("m-mf1");
        if (elMf1) elMf1.textContent = `${(acc.mean_f1_score * 100).toFixed(2)}%`;
    }
    if (telem.overall_purity_pct !== undefined) {
        const elPurity = document.getElementById("m-purity");
        if (elPurity) elPurity.textContent = `${Number(telem.overall_purity_pct).toFixed(1)}%`;
    }
    if (acc.per_class_metrics) {
        CLASS_UI_MAP.forEach(({ key, elemId, mode }) => {
            const el = document.getElementById(elemId);
            const m = acc.per_class_metrics[key];
            if (!el || !m) return;
            const gtPx = m.total_ground_truth_pixels || 0;
            if (gtPx === 0) {
                el.textContent = "idle";
                return;
            }
            const iouPct = (m.iou * 100).toFixed(1);
            if (mode === "recall") {
                const recPct = (m.recall * 100).toFixed(1);
                el.textContent = `${iouPct}% IoU (${recPct}% Rec)`;
            } else {
                const f1Pct = (m.f1_dice * 100).toFixed(1);
                el.textContent = `${iouPct}% IoU (${f1Pct}% F1)`;
            }
        });
    }

    // 5. Update 64-Nozzle Pneumatic Manifold & Live Charts
    const nowMs = Date.now();
    const pulses = payload.pneumatic_pulses || [];
    pulses.forEach(p => {
        if (typeof p.nozzle_index === "number" && p.nozzle_index >= 0 && p.nozzle_index < 64) {
            activeNozzleTimestamps[p.nozzle_index] = nowMs;
        }
    });
    for (let i = 0; i < 64; i++) {
        const cell = document.getElementById(`nozzle-cell-${i}`);
        if (cell) {
            cell.classList.toggle("active", nowMs - activeNozzleTimestamps[i] < 450);
        }
    }
    const pStats = payload.pneumatic_stats || {};
    const statsEl = document.getElementById("nozzle-stats-text");
    if (statsEl && pStats.total_scheduled !== undefined) {
        statsEl.textContent = `Scheduled: ${pStats.total_scheduled} | Fired: ${pStats.total_fired} | Active: ${pStats.active_items}`;
    }

    if (telem.instant_throughput_kg_hr !== undefined) {
        pushMetricPoint(throughputHistory, Number(telem.instant_throughput_kg_hr));
    }
    if (telem.net_rate_eur_per_hr !== undefined) {
        pushMetricPoint(profitHistory, Number(telem.net_rate_eur_per_hr));
    }
    if (payload.latency_ms !== undefined) {
        pushMetricPoint(latencyHistory, Number(payload.latency_ms));
    }
    renderAllCharts(telem);

    // 4. Update Inspection Stream & Recovery Log Table
    const tbody = document.getElementById("inspection-tbody");
    const itemsToAdd = (payload.newly_sorted && payload.newly_sorted.length > 0)
        ? payload.newly_sorted
        : (tbody.children.length === 0 && payload.sorted_history && payload.sorted_history.length > 0 ? payload.sorted_history : []);

    if (itemsToAdd.length > 0) {
        itemsToAdd.forEach(item => {
            // Check if item track_id already rendered to avoid duplicate rows
            if (document.getElementById(`row-track-${item.track_id}`)) return;

            const tr = document.createElement("tr");
            tr.id = `row-track-${item.track_id}`;
            const tagClass = getTagClass(item.class_id);
            tr.innerHTML = `
                <td><strong>#${item.track_id}</strong></td>
                <td><span class="tag ${tagClass}">${item.class_name}</span></td>
                <td>${(item.confidence * 100).toFixed(1)}%</td>
                <td>${item.area_cm2.toFixed(1)} cm²</td>
                <td>${item.estimated_mass_g.toFixed(1)} g</td>
                <td><code>${item.target_bin}</code></td>
                <td><strong>€${item.commodity_value_eur.toFixed(2)}</strong></td>
                <td><span class="tag ${item.is_hazardous ? 'tag-battery' : 'tag-pcb'}">${item.epr_compliance_status}</span></td>
            `;
            tbody.insertBefore(tr, tbody.firstChild);
            // Limit table to latest 20 items
            while (tbody.children.length > 20) {
                tbody.removeChild(tbody.lastChild);
            }
        });
    }
}

function getTagClass(cid) {
    switch (cid) {
        case 1: return "tag-pcb";
        case 2: return "tag-ic";
        case 3: return "tag-battery";
        case 4: return "tag-bfr";
        case 5:
        case 6:
        default: return "tag-metal";
    }
}

function initControls() {
    const pauseBtn = document.getElementById("btn-pause");
    pauseBtn.addEventListener("click", () => {
        isPaused = !isPaused;
        pauseBtn.textContent = isPaused ? "Resume Stream" : "Pause Stream";
    });

    const speedSlider = document.getElementById("slider-speed");
    const speedVal = document.getElementById("speed-val");
    speedSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        speedVal.textContent = `${val.toFixed(1)} m/s`;
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ action: "set_speed", speed_mps: val }));
        }
    });

    const confSlider = document.getElementById("slider-conf");
    const confVal = document.getElementById("conf-val");
    confSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        confVal.textContent = `${Math.round(val * 100)}%`;
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ action: "set_confidence", conf_threshold: val }));
        }
    });
}

function initFileUpload() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");

    dropzone.addEventListener("click", () => fileInput.click());

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.style.borderColor = "#00f2fe";
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.style.borderColor = "rgba(255, 255, 255, 0.15)";
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.style.borderColor = "rgba(255, 255, 255, 0.15)";
        if (e.dataTransfer.files.length > 0) {
            uploadMedia(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadMedia(e.target.files[0]);
        }
    });
}

async function uploadMedia(file) {
    const statusBox = document.getElementById("upload-status");
    statusBox.textContent = `Processing ${file.name}...`;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const resp = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });
        const res = await fetchJson(resp);
        if (res.success) {
            statusBox.textContent = res.is_video
                ? `Completed: ${file.name} (${res.frames_processed} video frames, ${res.num_detections} detections)`
                : `Completed: ${file.name} (${res.num_detections} items detected)`;
            if (res.annotated_base64) {
                document.getElementById("stream-canvas").src = `data:image/jpeg;base64,${res.annotated_base64}`;
            }
            if (res.telemetry) {
                updateDashboard({ telemetry: res.telemetry, newly_sorted: res.sorted_items });
            }
        } else {
            statusBox.textContent = `Error: ${res.error || 'Failed to process'}`;
        }
    } catch (err) {
        statusBox.textContent = `Upload error: ${err.message}`;
    }
}

async function fetchJson(resp) {
    return await resp.json();
}
