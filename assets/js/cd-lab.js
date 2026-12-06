/* AdaScope — Interactive Cluster Degree (CD) Intuition Lab */
(function () {
  const PRESETS = {
    low:  { r: 0.35, m: 2.5, c: 0.34 }, // CD ~ 0.21 (< 0.50)
    mid:  { r: 0.75, m: 4.5, c: 0.40 }, // CD ~ 0.74 [0.50, 1.00)
    high: { r: 0.95, m: 8.5, c: 0.56 }  // CD ~ 1.73 (>= 1.00)
  };

  let state = { r: 0.75, m: 4.5, c: 0.40, mode: "adascope", seed: 42 };
  let scene = { clusters: [], isolated: [], clutter: [] };

  function mulberry32(a) {
    return function () {
      let t = (a += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function computeCD() {
    return state.r * Math.log2(1 + state.m) * state.c;
  }

  function getRegime(cd) {
    if (cd < 0.50) return "low";
    if (cd < 1.00) return "mid";
    return "high";
  }

  function generateScene() {
    const rng = mulberry32(state.seed * 7919 + Math.round(state.r * 100) + Math.round(state.m * 10) * 13 + Math.round(state.c * 100) * 31);
    const W = 640, H = 400;
    const clusters = [];
    const isolated = [];
    const clutter = [];

    // Background IR cloud/clutter blobs
    for (let i = 0; i < 24; i++) {
      clutter.push({
        x: rng() * W,
        y: rng() * H,
        rx: 28 + rng() * 68,
        ry: 16 + rng() * 44,
        alpha: 0.03 + rng() * 0.06
      });
    }

    const numClusters = state.r < 0.25 ? 1 : (state.m > 7 ? 3 : 2 + (rng() > 0.45 ? 1 : 0));
    const spreadBase = 56 - (state.c - 0.12) * 52; // higher compactness -> tighter spread
    const centers = [];

    for (let k = 0; k < numClusters; k++) {
      let cx, cy, tries = 0;
      do {
        cx = 92 + rng() * (W - 184);
        cy = 78 + rng() * (H - 156);
        tries++;
      } while (tries < 30 && centers.some(p => Math.hypot(p.x - cx, p.y - cy) < 138));
      centers.push({ x: cx, y: cy });

      const count = Math.max(2, Math.round(state.m + (rng() - 0.5) * 1.6));
      const pts = [];
      const aspect = 0.72 + rng() * 0.65;
      for (let i = 0; i < count; i++) {
        const ang = rng() * Math.PI * 2;
        const rad = Math.pow(rng(), 0.75) * Math.max(12, spreadBase);
        const px = Math.min(W - 22, Math.max(22, cx + Math.cos(ang) * rad * aspect));
        const py = Math.min(H - 22, Math.max(22, cy + Math.sin(ang) * rad / aspect));
        pts.push({ x: px, y: py, intensity: 0.68 + rng() * 0.32, peripheral: rad > spreadBase * 0.68 });
      }
      clusters.push({ cx, cy, pts });
    }

    const totalClustered = clusters.reduce((s, cl) => s + cl.pts.length, 0);
    const estIsolated = Math.min(12, Math.max(0, Math.round(totalClustered * ((1 - state.r) / Math.max(0.12, state.r)))));
    for (let i = 0; i < estIsolated; i++) {
      let ix, iy, tries = 0;
      do {
        ix = 34 + rng() * (W - 68);
        iy = 34 + rng() * (H - 68);
        tries++;
      } while (tries < 25 && centers.some(p => Math.hypot(p.x - ix, p.y - iy) < 88));
      isolated.push({ x: ix, y: iy, intensity: 0.58 + rng() * 0.32 });
    }
    scene = { clusters, isolated, clutter };
  }

  function drawTarget(ctx, x, y, intensity) {
    const g = ctx.createRadialGradient(x, y, 0.5, x, y, 9.5);
    g.addColorStop(0, `rgba(255, 250, 235, ${intensity})`);
    g.addColorStop(0.35, `rgba(255, 168, 92, ${intensity * 0.72})`);
    g.addColorStop(1, "rgba(255, 120, 50, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, 9.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#FFFDF5";
    ctx.beginPath();
    ctx.arc(x, y, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }

  function renderCanvas() {
    const canvas = document.getElementById("cdCanvas");
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = 640, H = 400;
    if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
      canvas.width = W * dpr;
      canvas.height = H * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Dark IR thermal backdrop
    const bg = ctx.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, "#0E1525");
    bg.addColorStop(0.55, "#121C30");
    bg.addColorStop(1, "#0B111E");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Subtle IR background clouds / clutter
    scene.clutter.forEach(b => {
      const g = ctx.createRadialGradient(b.x, b.y, 4, b.x, b.y, Math.max(b.rx, b.ry));
      g.addColorStop(0, `rgba(148, 163, 184, ${b.alpha})`);
      g.addColorStop(1, "rgba(148, 163, 184, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(b.x, b.y, b.rx, b.ry, 0, 0, Math.PI * 2);
      ctx.fill();
    });

    const cell = 32; // C5 stride 32 semantic grid
    const allTargets = [...scene.isolated, ...scene.clusters.flatMap(c => c.pts)];

    // 2. Mode overlays
    if (state.mode === "adascope") {
      // Faint C5 stride-32 grid
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1;
      for (let x = 0; x <= W; x += cell) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
      }
      for (let y = 0; y <= H; y += cell) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
      }

      // GEDM active cells (existence = 1)
      const activeCells = new Set();
      allTargets.forEach(p => {
        const gx = Math.floor(p.x / cell);
        const gy = Math.floor(p.y / cell);
        activeCells.add(`${gx},${gy}`);
      });

      activeCells.forEach(key => {
        const [gx, gy] = key.split(",").map(Number);
        ctx.fillStyle = "rgba(217, 78, 31, 0.24)";
        ctx.fillRect(gx * cell + 1, gy * cell + 1, cell - 2, cell - 2);
        ctx.strokeStyle = "rgba(251, 146, 60, 0.72)";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(gx * cell + 1.5, gy * cell + 1.5, cell - 3, cell - 3);
      });

      // ARFR adaptive observation scopes around clusters (balanced contrast margin)
      scene.clusters.forEach(cl => {
        const xs = cl.pts.map(p => p.x), ys = cl.pts.map(p => p.y);
        const pad = state.c > 0.55 ? 26 : 32; // adaptive contrast margin
        const x0 = Math.max(6, Math.min(...xs) - pad);
        const y0 = Math.max(6, Math.min(...ys) - pad);
        const x1 = Math.min(W - 6, Math.max(...xs) + pad);
        const y1 = Math.min(H - 6, Math.max(...ys) + pad);

        ctx.save();
        ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        ctx.strokeStyle = "#38BDF8";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.restore();

        // Corner ticks
        ctx.fillStyle = "#38BDF8";
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.fillText("ARFR Scope", x0 + 5, Math.max(15, y0 - 5));
      });

      // Global branch safeguards isolated targets
      scene.isolated.forEach(p => {
        ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11, 0, Math.PI * 2);
        ctx.stroke();
      });
    } else if (state.mode === "legacy") {
      // Legacy boundary fitting: unstable tight hull omitting peripheral & isolated targets
      scene.clusters.forEach(cl => {
        const corePts = cl.pts.filter((p, idx) => !p.peripheral || idx < 2);
        const xs = corePts.map(p => p.x), ys = corePts.map(p => p.y);
        const x0 = Math.min(...xs) - 5;
        const y0 = Math.min(...ys) - 5;
        const x1 = Math.max(...xs) + 5;
        const y1 = Math.max(...ys) + 5;

        ctx.save();
        ctx.fillStyle = "rgba(239, 68, 68, 0.12)";
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        ctx.strokeStyle = "#F87171";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.restore();

        ctx.fillStyle = "#FCA5A5";
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.fillText(state.c > 0.55 ? "Tight Crop (No Contrast)" : "Unstable Hull", x0, Math.max(15, y0 - 5));

        // Peripheral targets missed outside tight fitted box
        cl.pts.forEach(p => {
          if (p.x < x0 || p.x > x1 || p.y < y0 || p.y > y1) {
            ctx.strokeStyle = "#F43F5E";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 11, 0, Math.PI * 2);
            ctx.stroke();
          }
        });
      });

      scene.isolated.forEach(p => {
        ctx.strokeStyle = "#F43F5E";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // 3. Render weak infrared targets on top
    allTargets.forEach(p => drawTarget(ctx, p.x, p.y, p.intensity));
  }

  function updateUI() {
    const lang = document.documentElement.getAttribute("data-lang") || "en";
    const dict = (window.I18N && window.I18N[lang]) || {};
    const cd = computeCD();
    const regime = getRegime(cd);

    const hud = document.getElementById("labRegimeHud");
    const hudText = document.getElementById("labHudText");
    const badge = document.getElementById("labRegimeBadge");
    const readout = document.getElementById("labLiveReadout");
    const ptr = document.getElementById("cdMeterPointer");
    const insight = document.getElementById("labInsightBox");
    const legend = document.getElementById("labLegend");

    const rMap = { low: "Low-CD", mid: "Mid-CD", high: "High-CD" };
    if (hud) hud.setAttribute("data-regime", regime);
    if (hudText) hudText.textContent = `${rMap[regime]} · ${cd.toFixed(2)}`;

    if (badge) {
      badge.setAttribute("data-regime", regime);
      const bKey = regime === "low" ? "cdLab.regimeLow" : regime === "mid" ? "cdLab.regimeMid" : "cdLab.regimeHigh";
      badge.textContent = dict[bKey] || rMap[regime];
    }

    if (readout) {
      readout.textContent = `CD = ${cd.toFixed(2)} = ${state.r.toFixed(2)} × log₂(1 + ${state.m.toFixed(1)}) × ${state.c.toFixed(2)}`;
    }

    // Map CD smoothly onto 3-zone track (1fr [0..0.5], 1fr [0.5..1.0], 1.4fr [1.0..2.2])
    let pct;
    if (cd <= 0.50) {
      pct = (cd / 0.50) * (1 / 3.4) * 100;
    } else if (cd <= 1.00) {
      pct = ((1 + (cd - 0.50) / 0.50) / 3.4) * 100;
    } else {
      pct = ((2 + Math.min(1.2, cd - 1.00) / 1.2 * 1.4) / 3.4) * 100;
    }
    if (ptr) ptr.style.left = `${Math.max(3, Math.min(97, pct)).toFixed(1)}%`;

    if (insight) {
      const iKey = regime === "low" ? "cdLab.insightLow" : regime === "mid" ? "cdLab.insightMid" : "cdLab.insightHigh";
      insight.innerHTML = dict[iKey] || "";
    }

    if (legend) {
      const items = [
        { color: "#FF9F5A", label: dict["cdLab.legTarget"] || "Weak IR Targets" }
      ];
      if (state.mode === "adascope") {
        items.push({ color: "rgba(217,78,31,0.7)", label: dict["cdLab.legGedm"] || "GEDM Active Grid" });
        items.push({ color: "#38BDF8", label: dict["cdLab.legArfr"] || "ARFR Adaptive Scope" });
      } else if (state.mode === "legacy") {
        items.push({ color: "#F87171", label: dict["cdLab.legLegacy"] || "Unstable Fitted Hull" });
        items.push({ color: "#F43F5E", label: dict["cdLab.legMissed"] || "Missed Target" });
      }
      legend.innerHTML = items.map(it =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span>${it.label}</span>`
      ).join("");
    }

    const vR = document.getElementById("valR");
    const vM = document.getElementById("valM");
    const vC = document.getElementById("valC");
    if (vR) vR.textContent = state.r.toFixed(2);
    if (vM) vM.textContent = state.m.toFixed(1);
    if (vC) vC.textContent = state.c.toFixed(2);
  }

  function syncSliders() {
    const sR = document.getElementById("sliderR");
    const sM = document.getElementById("sliderM");
    const sC = document.getElementById("sliderC");
    if (sR) sR.value = state.r;
    if (sM) sM.value = state.m;
    if (sC) sC.value = state.c;
  }

  function refreshAll() {
    generateScene();
    renderCanvas();
    updateUI();
  }

  function init() {
    const sR = document.getElementById("sliderR");
    const sM = document.getElementById("sliderM");
    const sC = document.getElementById("sliderC");
    if (!sR || !sM || !sC) return;

    function onSlider() {
      state.r = parseFloat(sR.value);
      state.m = parseFloat(sM.value);
      state.c = parseFloat(sC.value);
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("is-active"));
      refreshAll();
    }
    sR.addEventListener("input", onSlider);
    sM.addEventListener("input", onSlider);
    sC.addEventListener("input", onSlider);

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-preset");
        if (!PRESETS[key]) return;
        state.r = PRESETS[key].r;
        state.m = PRESETS[key].m;
        state.c = PRESETS[key].c;
        document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("is-active", b === btn));
        syncSliders();
        refreshAll();
      });
    });

    document.querySelectorAll(".lab-mode-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.mode = btn.getAttribute("data-lab-mode");
        document.querySelectorAll(".lab-mode-btn").forEach(b => b.classList.toggle("is-active", b === btn));
        renderCanvas();
        updateUI();
      });
    });

    const regen = document.getElementById("labRegenBtn");
    if (regen) {
      regen.addEventListener("click", () => {
        state.seed += 1;
        refreshAll();
      });
    }

    syncSliders();
    refreshAll();
  }

  window.CDLab = { init, refreshLang: updateUI };
})();
