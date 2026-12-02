/* Shared Frontend Controller for SPECTRA // SORT V4.2 (Pages 1-7) */

(function () {
  let isPaused = false;
  let ws = null;
  let selectedRecipeId = "RCP-8842-REV3";
  const activeNozzleTimestamps = new Array(64).fill(0);
  const sessionSortedItems = [];
  let lastTelem = {};

  document.addEventListener("DOMContentLoaded", () => {
    const page = document.body.dataset.page || "live";

    initNavDropdown();
    initNozzleStrip();
    initLiveControls();

    if (page === "live" || page === "analytics") {
      initWebSocket(page);
    }
    if (page === "analytics") {
      initAnalyticsExports();
    }
    if (page === "model-lab") {
      loadBenchmarks();
    }
    if (page === "inspector") {
      initMediaInspector();
    }
    if (page === "recipes") {
      initRecipePageUI();
    }
    if (page === "fleet") {
      initFleetPage();
    }
  });

  function initNavDropdown() {
    const btn = document.getElementById("nav-menu-btn");
    const panel = document.getElementById("nav-menu-panel");
    const chevron = document.getElementById("nav-menu-chevron");
    if (!btn || !panel) return;

    function setOpen(open) {
      panel.classList.toggle("hidden", !open);
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      if (chevron) {
        chevron.style.transform = open ? "rotate(180deg)" : "rotate(0deg)";
      }
    }

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const currentlyHidden = panel.classList.contains("hidden");
      setOpen(currentlyHidden);
    });

    document.addEventListener("click", (e) => {
      if (!panel.contains(e.target) && !btn.contains(e.target)) {
        setOpen(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setOpen(false);
    });
  }

  function initWebSocket(page) {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
    const statusEl = document.getElementById("connection-status");

    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      if (statusEl) statusEl.textContent = "STREAMING";
    };
    ws.onmessage = (event) => {
      if (isPaused) return;
      const payload = JSON.parse(event.data);
      updateHeaderTelemetry(payload);
      if (page === "live") {
        updateLiveOperations(payload);
      } else if (page === "analytics") {
        updateAnalyticsPage(payload);
      }
    };
    ws.onclose = () => {
      if (statusEl) statusEl.textContent = "RECONNECTING";
      setTimeout(() => initWebSocket(page), 2000);
    };
  }

  function updateHeaderTelemetry(payload) {
    const fpsEl = document.getElementById("header-fps");
    const latEl = document.getElementById("header-latency");
    if (fpsEl && payload.fps !== undefined) fpsEl.textContent = `${Number(payload.fps).toFixed(1)} FPS`;
    if (latEl && payload.latency_ms !== undefined) latEl.textContent = `${Number(payload.latency_ms).toFixed(1)} ms`;
  }

  function initNozzleStrip() {
    const bar = document.getElementById("nozzle-bar");
    if (!bar) return;
    bar.innerHTML = "";
    for (let i = 0; i < 64; i++) {
      const cell = document.createElement("div");
      cell.id = `nozzle-cell-${i}`;
      cell.className = "h-5 rounded-sm bg-slate-800 transition-colors";
      cell.title = `Jet #${i + 1}: Ready`;
      bar.appendChild(cell);
    }
  }

  function initLiveControls() {
    const velSlider = document.getElementById("slider-velocity");
    const velVal = document.getElementById("val-velocity");
    if (velSlider && velVal) {
      velSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        velVal.textContent = `${val.toFixed(1)} m/s`;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ action: "set_speed", speed_mps: val }));
        }
      });
    }

    const confSlider = document.getElementById("slider-conf");
    const confVal = document.getElementById("val-conf");
    if (confSlider && confVal) {
      confSlider.addEventListener("input", (e) => {
        const pct = parseFloat(e.target.value);
        const norm = pct > 1 ? pct / 100.0 : pct;
        confVal.textContent = `${Math.round(norm * 100)}%`;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ action: "set_confidence", conf_threshold: norm }));
        }
      });
    }

    const streamBtn = document.getElementById("btn-stream-toggle");
    const streamIcon = document.getElementById("icon-stream");
    const streamText = document.getElementById("text-stream");
    if (streamBtn) {
      streamBtn.addEventListener("click", () => {
        isPaused = !isPaused;
        if (streamIcon) {
          streamIcon.textContent = isPaused ? "play_arrow" : "pause";
          streamIcon.className = `material-symbols-outlined text-xs ${isPaused ? "text-amber-400" : "text-emerald-400"}`;
        }
        if (streamText) streamText.textContent = isPaused ? "PAUSED" : "LIVE STREAM";
      });
    }

    // Channel preview filter tabs on Page 1
    const streamImg = document.getElementById("stream-canvas");
    const channelButtons = document.querySelectorAll(".px-3.py-2.bg-surface-subtle .font-mono button");
    channelButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        channelButtons.forEach((b) => {
          b.className = "px-2 py-0.5 rounded text-slate-400 hover:text-slate-200 hover:bg-white/5 transition-colors";
        });
        btn.className = "px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 font-medium flex items-center gap-1.5";
        if (streamImg) {
          const label = btn.textContent || "";
          if (label.includes("NIR")) streamImg.style.filter = "grayscale(100%) contrast(145%)";
          else if (label.includes("Mask")) streamImg.style.filter = "saturate(175%) contrast(120%)";
          else streamImg.style.filter = "none";
        }
      });
    });
  }

  function getClassStyle(cid) {
    switch (cid) {
      case 1: return { bg: "bg-emerald-500/15", text: "text-emerald-400", dot: "bg-emerald-400", short: "Bin 1" };
      case 2: return { bg: "bg-purple-500/15", text: "text-purple-400", dot: "bg-purple-400", short: "Bin 2" };
      case 3: return { bg: "bg-rose-500/20", text: "text-rose-300", dot: "bg-rose-400", short: "Bin 3" };
      case 4: return { bg: "bg-amber-500/15", text: "text-amber-400", dot: "bg-amber-400", short: "Bin 4" };
      case 5: return { bg: "bg-cyan-500/15", text: "text-cyan-400", dot: "bg-cyan-400", short: "Bin 5" };
      case 6:
      default: return { bg: "bg-orange-500/15", text: "text-orange-400", dot: "bg-orange-400", short: "Bin 6" };
    }
  }

  function updateLiveOperations(payload) {
    const streamImg = document.getElementById("stream-canvas");
    if (streamImg && payload.frame_base64) {
      streamImg.src = `data:image/jpeg;base64,${payload.frame_base64}`;
    }

    const trackHud = document.getElementById("stream-encoder-hud");
    if (trackHud && payload.active_tracklets) {
      const vel = document.getElementById("slider-velocity")?.value || "2.5";
      trackHud.textContent = `SYNCHRONIZED ENCODER: ${Number(vel).toFixed(1)} m/s (TRACKING ${payload.active_tracklets.length} OBJECTS)`;
    }

    const t = payload.telemetry || {};
    lastTelem = t;

    const kpiTp = document.getElementById("kpi-throughput");
    const kpiTpTons = document.getElementById("kpi-throughput-tons");
    const kpiSorted = document.getElementById("kpi-sorted");
    const kpiAnnex = document.getElementById("kpi-annex-vii");
    const kpiPurity = document.getElementById("kpi-purity");
    const kpiPurityBar = document.getElementById("kpi-purity-bar");
    const kpiLat = document.getElementById("kpi-latency");

    if (kpiTp && t.instant_throughput_kg_hr !== undefined) kpiTp.textContent = Number(t.instant_throughput_kg_hr).toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (kpiTpTons && t.instant_throughput_tons_hr !== undefined) kpiTpTons.textContent = `${Number(t.instant_throughput_tons_hr).toFixed(2)} t/h`;
    if (kpiSorted && t.total_items_processed !== undefined) kpiSorted.textContent = Number(t.total_items_processed).toLocaleString();
    if (kpiAnnex && t.annex_vii_mandatory_extractions !== undefined) kpiAnnex.textContent = `${t.annex_vii_mandatory_extractions} Annex VII Isolated`;
    if (kpiPurity && t.overall_purity_pct !== undefined) {
      const pct = Number(t.overall_purity_pct).toFixed(2);
      kpiPurity.textContent = `${pct}%`;
      if (kpiPurityBar) kpiPurityBar.style.width = `${Math.min(100, Number(t.overall_purity_pct))}%`;
    }
    if (kpiLat && payload.latency_ms !== undefined) kpiLat.textContent = Number(payload.latency_ms).toFixed(1);

    // 64-Nozzle Manifold live highlights
    const nowMs = Date.now();
    (payload.pneumatic_pulses || []).forEach((p) => {
      const idx = p.valve_idx !== undefined ? p.valve_idx : p.nozzle_index;
      if (typeof idx === "number" && idx >= 0 && idx < 64) {
        activeNozzleTimestamps[idx] = nowMs;
      }
    });
    for (let i = 0; i < 64; i++) {
      const cell = document.getElementById(`nozzle-cell-${i}`);
      if (!cell) continue;
      const isFiring = nowMs - activeNozzleTimestamps[i] < 450;
      cell.className = isFiring
        ? "h-6 rounded-sm bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.8)] animate-pulse"
        : "h-5 rounded-sm bg-slate-800";
    }
    const ps = payload.pneumatic_stats || {};
    const nsText = document.getElementById("nozzle-stats-text");
    if (nsText && ps.total_scheduled !== undefined) {
      const fired = ps.total_fired !== undefined ? ps.total_fired : (ps.total_ejected || 0);
      const active = ps.active_items !== undefined ? ps.active_items : (ps.pending_pulses || 0);
      nsText.innerHTML = `Scheduled: <b class="text-white">${ps.total_scheduled}</b> <span class="text-slate-600">·</span> Fired: <b class="text-emerald-400">${fired}</b> <span class="text-slate-600">·</span> Active: <b class="text-cyan-400">${active}</b>`;
    }

    // Update Discharge Table
    const tbody = document.getElementById("inspection-tbody");
    const items = (payload.newly_sorted && payload.newly_sorted.length > 0)
      ? payload.newly_sorted
      : (tbody && tbody.children.length === 0 && payload.sorted_history ? payload.sorted_history : []);

    if (tbody && items.length > 0) {
      items.forEach((item) => {
        sessionSortedItems.unshift(item);
        if (sessionSortedItems.length > 200) sessionSortedItems.pop();
        if (document.getElementById(`row-track-${item.track_id}`)) return;
        const st = getClassStyle(item.class_id);
        const tr = document.createElement("tr");
        tr.id = `row-track-${item.track_id}`;
        tr.className = item.class_id === 3 ? "bg-rose-500/10 text-rose-200" : "hover:bg-white/5 text-slate-300";
        tr.innerHTML = `
          <td class="py-1.5 font-medium">#${item.track_id}</td>
          <td class="py-1.5"><span class="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium ${st.bg} ${st.text}"><span class="w-1 h-1 rounded-full ${st.dot}"></span>${item.class_name}</span></td>
          <td class="py-1.5 text-right ${st.text}">${(item.confidence * 100).toFixed(1)}%</td>
          <td class="py-1.5 text-right">${Number(item.estimated_mass_g || 0).toFixed(1)}g</td>
          <td class="py-1.5 text-right ${st.text}">${item.target_bin || st.short}</td>
          <td class="py-1.5 text-right text-slate-400">${item.epr_compliance_status || "PASS"}</td>
        `;
        tbody.insertBefore(tr, tbody.firstChild);
        while (tbody.children.length > 12) tbody.removeChild(tbody.lastChild);
      });
    }
  }

  function updateAnalyticsPage(payload) {
    const t = payload.telemetry || {};
    lastTelem = t;
    const tpEl = document.getElementById("an-throughput-pace");
    const latEl = document.getElementById("an-latency-val");
    const hazEl = document.getElementById("an-annex-count");
    if (tpEl && t.instant_throughput_kg_hr !== undefined) tpEl.textContent = `Pace: ${Number(t.instant_throughput_kg_hr).toFixed(0)} kg/hr`;
    if (latEl && payload.latency_ms !== undefined) latEl.textContent = Number(payload.latency_ms).toFixed(1);
    if (hazEl && t.annex_vii_mandatory_extractions !== undefined) hazEl.textContent = `${t.annex_vii_mandatory_extractions} units`;
  }

  function initAnalyticsExports() {
    const btnCsv = document.getElementById("btn-export-csv");
    const btnJson = document.getElementById("btn-export-json");
    if (btnJson) {
      btnJson.addEventListener("click", () => {
        const blob = new Blob([JSON.stringify({ telemetry: lastTelem, items: sessionSortedItems }, null, 2)], { type: "application/json" });
        triggerDownload(blob, "spectra_shift_report.json");
      });
    }
    if (btnCsv) {
      btnCsv.addEventListener("click", () => {
        const rows = ["track_id,class_id,class_name,confidence,estimated_mass_g,target_bin,compliance"];
        sessionSortedItems.forEach((it) => {
          rows.push(`${it.track_id},${it.class_id},"${it.class_name}",${it.confidence},${it.estimated_mass_g},"${it.target_bin}","${it.epr_compliance_status}"`);
        });
        const blob = new Blob([rows.join("\n")], { type: "text/csv" });
        triggerDownload(blob, "spectra_telemetry_stream.csv");
      });
    }
  }

  async function loadBenchmarks() {
    try {
      const resp = await fetch("/api/benchmarks");
      const data = await resp.json();
      const rep = data.benchmark_report;
      if (!rep) return;
      const m = rep["4ch_raw_argmax"] || rep["4ch_rgb_swir"];
      if (!m) return;
      const elMiou = document.getElementById("lab-miou");
      const elOa = document.getElementById("lab-oa");
      const elMf1 = document.getElementById("lab-mf1");
      if (elMiou) elMiou.textContent = `${(m.mean_iou * 100).toFixed(2)}%`;
      if (elOa) elOa.textContent = `${(m.overall_pixel_accuracy * 100).toFixed(2)}%`;
      if (elMf1) elMf1.textContent = `${(m.mean_f1_score * 100).toFixed(2)}%`;
    } catch (e) {
      console.warn("Benchmark load skipped:", e);
    }
  }

  function initMediaInspector() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const uploadBtn = document.getElementById("btn-upload-sample");
    const dlBtn = document.getElementById("btn-download-annotated");

    if (uploadBtn && fileInput) uploadBtn.addEventListener("click", () => fileInput.click());
    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("dragover", (e) => { e.preventDefault(); });
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length > 0) handleInspectorUpload(e.dataTransfer.files[0]);
      });
    }
    if (fileInput) {
      fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) handleInspectorUpload(e.target.files[0]);
      });
    }
    if (dlBtn) {
      dlBtn.addEventListener("click", () => {
        const predImg = document.getElementById("inspector-pred-img");
        if (predImg && predImg.src.startsWith("data:image")) {
          const a = document.createElement("a");
          a.href = predImg.src;
          a.download = "spectra_annotated_output.jpg";
          a.click();
        }
      });
    }
  }

  async function handleInspectorUpload(file) {
    const statusEl = document.getElementById("upload-status");
    const origImg = document.getElementById("inspector-orig-img");
    const predImg = document.getElementById("inspector-pred-img");
    const emptyHint = document.getElementById("inspector-empty-hint");

    if (statusEl) statusEl.textContent = `Analyzing ${file.name}...`;
    if (origImg && file.type.startsWith("image/")) {
      origImg.src = URL.createObjectURL(file);
      origImg.classList.remove("hidden");
    }

    const formData = new FormData();
    formData.append("file", file);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: formData });
      const res = await resp.json();
      if (res.success) {
        if (emptyHint) emptyHint.classList.add("hidden");
        if (statusEl) {
          statusEl.textContent = res.is_video
            ? `Analyzed ${res.frames_processed} video frames · ${res.num_detections} detections`
            : `Completed · ${res.num_detections} detections`;
        }
        if (predImg && res.annotated_base64) {
          predImg.src = `data:image/jpeg;base64,${res.annotated_base64}`;
          predImg.classList.remove("hidden");
        }
      } else if (statusEl) {
        statusEl.textContent = `Error: ${res.error}`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Upload failed: ${err.message}`;
    }
  }

  function initRecipePageUI() {
    document.querySelectorAll("[data-recipe-card]").forEach((card) => {
      card.addEventListener("click", () => {
        document.querySelectorAll("[data-recipe-card]").forEach((c) => {
          c.classList.remove("ring-1", "ring-primary", "bg-surface-container-high");
          c.classList.add("bg-surface-container");
        });
        card.classList.remove("bg-surface-container");
        card.classList.add("ring-1", "ring-primary", "bg-surface-container-high");
        const titleEl = document.getElementById("active-recipe-title");
        const name = card.getAttribute("data-recipe-name");
        const rid = card.getAttribute("data-recipe-id");
        if (titleEl && name) titleEl.textContent = name.toUpperCase();
        if (rid) selectedRecipeId = rid;
      });
    });

    const deployBtns = [
      document.getElementById("btn-deploy-recipe-top"),
      ...Array.from(document.querySelectorAll("button")).filter((b) =>
        (b.textContent || "").includes("Deploy Configuration to Sorter")
      ),
    ].filter(Boolean);

    deployBtns.forEach((btn) => {
      btn.addEventListener("click", async () => {
        const statusPill = document.getElementById("recipe-status-pill");
        try {
          const resp = await fetch("/api/recipes/apply", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ recipe_id: selectedRecipeId }),
          });
          const data = await resp.json();
          if (data.success && statusPill) {
            statusPill.textContent = `APPLIED: ${data.active_recipe_id}`;
          }
        } catch (err) {
          if (statusPill) statusPill.textContent = `ERR: ${err.message}`;
        }
      });
    });

    const resetBtn = document.getElementById("btn-reset-recipe");
    if (resetBtn) {
      resetBtn.addEventListener("click", async () => {
        const statusPill = document.getElementById("recipe-status-pill");
        const resp = await fetch("/api/recipes/reset", { method: "POST" });
        const data = await resp.json();
        if (data.success && statusPill) {
          statusPill.textContent = `RESET TO ${data.active_recipe_id}`;
        }
      });
    }
  }

  function initFleetPage() {
    async function pollFleet() {
      try {
        const resp = await fetch("/api/fleet");
        const data = await resp.json();
        const tpPlant = document.getElementById("fleet-plant-tp");
        const tpCell = document.getElementById("fleet-cell04b-tp");
        const purCell = document.getElementById("fleet-cell04b-purity");
        const list = document.getElementById("fleet-incident-list");

        if (tpPlant && data.plant_throughput_t_hr !== undefined) tpPlant.textContent = `${Number(data.plant_throughput_t_hr).toFixed(2)} t/h`;
        if (tpCell && data.cell_04b) tpCell.textContent = `${Number(data.cell_04b.throughput_t_hr).toFixed(2)} t/h`;
        if (purCell && data.cell_04b) purCell.textContent = `${Number(data.cell_04b.purity_pct).toFixed(2)}%`;

        if (list && Array.isArray(data.incidents) && data.incidents.length > 0) {
          list.innerHTML = data.incidents
            .map(
              (ev) => `
              <div class="p-2 rounded bg-surface-container flex flex-col gap-1">
                <div class="flex items-center justify-between font-label-mono-sm text-label-mono-sm">
                  <span class="text-primary font-bold">[${ev.source}]</span>
                  <span class="text-on-surface-variant">${ev.timestamp}</span>
                </div>
                <p class="font-body-sm text-body-sm text-on-surface">${ev.message}</p>
              </div>`
            )
            .join("");
        }
      } catch (e) {
        console.warn("Fleet poll skipped:", e);
      }
    }
    pollFleet();
    setInterval(pollFleet, 2500);
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }
})();
