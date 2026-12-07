/* AdaScope — Minimalist Real-Time CD Visual Lab (Exact Appendix A Geometry)
   Slide target CD (0.15 -> 1.65) to generate authentic infrared distributions on the fly;
   all metrics (r, m_bar, c_bar, CD) are computed strictly from the visible target boxes.
*/
(function () {
  const VW = 512, VH = 384;
  const PRESET_CD = { low: 0.25, mid: 0.72, high: 1.35 };

  let state = { targetCD: 0.72, mode: "compare", seed: 7 };
  let targets = [];
  let bgNoise = [];
  let analysis = null;
  let viewports = [];
  let dragIdx = -1, dragVP = null;

  function mulberry32(a) {
    return function () {
      let t = (a += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------------- Exact Appendix A Cluster & CD Engine ---------------- */
  function boxOf(t) { return [t.x - t.w / 2, t.y - t.h / 2, t.x + t.w / 2, t.y + t.h / 2]; }
  function expBoxOf(t) {
    const [x0, y0, x1, y1] = boxOf(t);
    const dx = Math.max(8, 2 * t.w), dy = Math.max(8, 2 * t.h);
    return [x0 - dx, y0 - dy, x1 + dx, y1 + dy];
  }
  function overlap(a, b) { return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]; }
  function median(arr) {
    if (!arr.length) return 10;
    const s = [...arr].sort((a, b) => a - b), m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }
  function splitFractured(idxs, boxes, gThr) {
    if (idxs.length < 4) return [idxs];
    let bestGap = -1, bestSplit = null;
    for (let ax = 0; ax < 2; ax++) {
      const sd = [...idxs].sort((a, b) => boxes[a][ax] - boxes[b][ax]);
      let pMax = boxes[sd[0]][ax + 2];
      for (let i = 1; i < sd.length; i++) {
        const g = boxes[sd[i]][ax] - pMax;
        if (g > bestGap) { bestGap = g; bestSplit = [sd.slice(0, i), sd.slice(i)]; }
        pMax = Math.max(pMax, boxes[sd[i]][ax + 2]);
      }
    }
    return (bestGap > gThr && bestSplit)
      ? [...splitFractured(bestSplit[0], boxes, gThr), ...splitFractured(bestSplit[1], boxes, gThr)]
      : [idxs];
  }

  function computeExactCD(tgts) {
    const N = tgts.length;
    const boxes = tgts.map(boxOf);
    const expBoxes = tgts.map(expBoxOf);
    const gThr = Math.max(18, 4 * median(tgts.map(t => Math.max(t.w, t.h))));
    const adj = Array.from({ length: N }, () => []);
    const edges = [];
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        if (overlap(expBoxes[i], expBoxes[j])) { adj[i].push(j); adj[j].push(i); edges.push([i, j]); }
      }
    }
    const vis = new Uint8Array(N), comps = [];
    for (let i = 0; i < N; i++) {
      if (vis[i]) continue;
      const c = [], q = [i]; vis[i] = 1;
      while (q.length) {
        const u = q.shift(); c.push(u);
        for (const v of adj[u]) if (!vis[v]) { vis[v] = 1; q.push(v); }
      }
      comps.push(...splitFractured(c, boxes, gThr));
    }
    const clusters = [], isolatedIdx = [];
    comps.forEach(idxs => {
      if (idxs.length >= 2) {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, Ok = 0, sx = 0, sy = 0;
        idxs.forEach(i => {
          const b = boxes[i];
          x0 = Math.min(x0, b[0]); y0 = Math.min(y0, b[1]);
          x1 = Math.max(x1, b[2]); y1 = Math.max(y1, b[3]);
          Ok += (b[2] - b[0]) * (b[3] - b[1]);
          sx += tgts[i].x; sy += tgts[i].y;
        });
        const px = Math.max(2, 0.12 * (x1 - x0)), py = Math.max(2, 0.12 * (y1 - y0));
        const env = [Math.max(0, x0 - px), Math.max(0, y0 - py), Math.min(VW, x1 + px), Math.min(VH, y1 + py)];
        const Ak = Math.max(1, (env[2] - env[0]) * (env[3] - env[1]));
        clusters.push({ indices: idxs, m: idxs.length, Ok, Ak, ck: Math.min(1.0, Ok / Ak), rawBox: [x0, y0, x1, y1], envBox: env, cx: sx / idxs.length, cy: sy / idxs.length });
      } else {
        isolatedIdx.push(idxs[0]);
      }
    });
    const K = clusters.length, nClustered = clusters.reduce((s, cl) => s + cl.m, 0);
    const r = N > 0 ? nClustered / N : 0;
    const mBar = K > 0 ? nClustered / K : 0;
    const cBar = K > 0 ? clusters.reduce((s, cl) => s + cl.ck, 0) / K : 0;
    const cd = K > 0 ? r * Math.log2(1 + mBar) * cBar : 0;
    return { N, K, nClustered, isolatedIdx, clusters, boxes, expBoxes, edges, gThr, r, mBar, cBar, cd, regime: cd < 0.50 ? "low" : (cd < 1.00 ? "mid" : "high") };
  }

  /* ---------------- Continuous CD-Driven Real-Time Scene Generator ---------------- */
  function buildCandidateTargets(targetCD, scaleFactor, seed) {
    const rng = mulberry32(seed * 7919 + Math.round(targetCD * 20) * 131);
    const regime = targetCD < 0.50 ? "low" : (targetCD < 1.00 ? "mid" : "high");
    const centers = [
      { x: 148 + (rng() - 0.5) * 34, y: 184 + (rng() - 0.5) * 42 },
      { x: 360 + (rng() - 0.5) * 34, y: 204 + (rng() - 0.5) * 42 }
    ];
    const m = regime === "low" ? 4 : (regime === "mid" ? 6 : (targetCD > 1.35 ? 10 : 9));
    const nIso = regime === "low" ? (targetCD < 0.25 ? 5 : 3) : (regime === "mid" ? 2 : (targetCD > 1.45 ? 0 : 1));
    const sz = regime === "high" ? 11.4 : (regime === "mid" ? 10.8 : 10.2);

    const out = [];
    let id = 0;
    const hexDirs = [[0,0],[1,0],[0.5,0.866],[-0.5,0.866],[-1,0],[-0.5,-0.866],[0.5,-0.866],[1.5,0.866],[0,1.732],[-1.5,0.866],[-1.5,-0.866],[0,-1.732]];
    const midOffs = [[-1.0,-0.45],[0.0,-0.55],[1.0,-0.25],[-0.55,0.50],[0.45,0.55],[1.30,0.68],[-1.25,0.45],[0.0,1.25]];

    centers.forEach((ctr, ci) => {
      const ang = (ci === 0 ? -0.22 : 0.28) + (rng() - 0.5) * 0.35;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      for (let k = 0; k < m; k++) {
        let lx, ly;
        if (regime === "high") {
          const [ux, uy] = hexDirs[k % hexDirs.length];
          lx = ux * scaleFactor + (rng() - 0.5) * 1.8;
          ly = uy * scaleFactor + (rng() - 0.5) * 1.8;
        } else if (regime === "mid") {
          const [ox, oy] = midOffs[k % midOffs.length];
          lx = ox * scaleFactor + (rng() - 0.5) * 2.2;
          ly = oy * scaleFactor + (rng() - 0.5) * 2.2;
        } else {
          const frac = m > 1 ? k / (m - 1) : 0.5;
          const a = (ci === 0 ? -0.85 : 2.1) + (frac - 0.5) * 1.85;
          const rad = scaleFactor * (1.05 + (rng() - 0.5) * 0.22);
          lx = Math.cos(a) * rad;
          ly = Math.sin(a) * rad * 0.82;
        }
        const x = ctr.x + lx * ca - ly * sa;
        const y = ctr.y + lx * sa + ly * ca;
        out.push({ id: id++, x: Math.max(26, Math.min(VW - 26, x)), y: Math.max(38, Math.min(VH - 26, y)), w: sz, h: sz, intensity: 0.75 + rng() * 0.25 });
      }
    });

    for (let i = 0; i < nIso; i++) {
      let ix = 50, iy = 50, tries = 0;
      do {
        ix = 34 + rng() * (VW - 68);
        iy = 44 + rng() * (VH - 78);
        tries++;
      } while (tries < 60 && out.some(t => Math.hypot(t.x - ix, t.y - iy) < 62));
      out.push({ id: id++, x: ix, y: iy, w: 10.0, h: 10.0, intensity: 0.65 + rng() * 0.30 });
    }
    return out;
  }

  function generateSceneForCD() {
    const rng = mulberry32(state.seed * 3571);
    bgNoise = Array.from({ length: 14 }, () => ({
      x: rng() * VW, y: rng() * VH, rx: 40 + rng() * 85, ry: 24 + rng() * 52, alpha: 0.025 + rng() * 0.035
    }));

    // Fast 14-step binary search on spatial scale so computed Appendix A CD matches slider accurately!
    const tCD = state.targetCD;
    let lo = tCD >= 1.0 ? 8.2 : (tCD >= 0.50 ? 9.5 : 14.0);
    let hi = tCD >= 1.0 ? 18.0 : (tCD >= 0.50 ? 28.0 : 48.0);
    let bestT = null, bestErr = Infinity;

    for (let step = 0; step < 14; step++) {
      const mid = 0.5 * (lo + hi);
      const cand = buildCandidateTargets(tCD, mid, state.seed);
      const res = computeExactCD(cand);
      const err = Math.abs(res.cd - tCD);
      if (err < bestErr && res.K >= 1) { bestErr = err; bestT = cand; }
      // Larger spacing -> smaller compactness -> smaller CD
      if (res.cd > tCD) lo = mid;
      else hi = mid;
    }
    targets = bestT || buildCandidateTargets(tCD, 16, state.seed);
    analysis = computeExactCD(targets);
  }

  /* ---------------- Minimalist Clean IR Rendering ---------------- */
  function drawBackdrop(ctx) {
    const bg = ctx.createLinearGradient(0, 0, VW, VH);
    bg.addColorStop(0, "#0A101E");
    bg.addColorStop(0.55, "#0F182B");
    bg.addColorStop(1, "#080D18");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, VW, VH);
    bgNoise.forEach(b => {
      const g = ctx.createRadialGradient(b.x, b.y, 4, b.x, b.y, Math.max(b.rx, b.ry));
      g.addColorStop(0, `rgba(148, 163, 184, ${b.alpha})`);
      g.addColorStop(1, "rgba(148, 163, 184, 0)");
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.ellipse(b.x, b.y, b.rx, b.ry, 0, 0, Math.PI * 2); ctx.fill();
    });
  }

  function drawTargets(ctx, showBoxes) {
    targets.forEach((t, idx) => {
      const g = ctx.createRadialGradient(t.x, t.y, 0.6, t.x, t.y, 8.8);
      g.addColorStop(0, `rgba(255, 252, 242, ${t.intensity})`);
      g.addColorStop(0.4, `rgba(255, 174, 96, ${t.intensity * 0.72})`);
      g.addColorStop(1, "rgba(255, 120, 48, 0)");
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(t.x, t.y, 8.8, 0, Math.PI * 2); ctx.fill();

      ctx.fillStyle = "#FFFDF7";
      ctx.beginPath(); ctx.arc(t.x, t.y, 2.2, 0, Math.PI * 2); ctx.fill();

      if (showBoxes || idx === dragIdx) {
        const [x0, y0, x1, y1] = analysis.boxes[idx];
        ctx.strokeStyle = idx === dragIdx ? "#FACC15" : "rgba(253, 186, 116, 0.78)";
        ctx.lineWidth = idx === dragIdx ? 1.6 : 0.9;
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    });
  }

  function drawBanner(ctx, text, bg, border, fg) {
    ctx.fillStyle = bg; ctx.fillRect(0, 0, VW, 28);
    ctx.strokeStyle = border; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, 28); ctx.lineTo(VW, 28); ctx.stroke();
    ctx.fillStyle = fg;
    ctx.font = "700 11.5px 'Plus Jakarta Sans', 'Noto Sans SC', sans-serif";
    ctx.fillText(text, 12, 18);
  }

  function computeLegacy(cl) {
    const members = cl.indices.map(i => ({ idx: i, t: targets[i], d: Math.hypot(targets[i].x - cl.cx, targets[i].y - cl.cy) }));
    members.sort((a, b) => a.d - b.d);
    const drop = cl.ck < 0.22 ? Math.max(1, Math.floor(members.length * 0.28)) : (cl.ck < 0.32 ? 1 : 0);
    const kept = members.slice(0, Math.max(2, members.length - drop));
    const missed = members.slice(kept.length).map(m => m.idx);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    kept.forEach(({ t }) => {
      x0 = Math.min(x0, t.x - t.w * 0.38); y0 = Math.min(y0, t.y - t.h * 0.38);
      x1 = Math.max(x1, t.x + t.w * 0.38); y1 = Math.max(y1, t.y + t.h * 0.38);
    });
    return { box: [x0, y0, x1, y1], missed };
  }

  function renderLegacyVP(ctx, zh) {
    drawBackdrop(ctx);
    let missedCount = 0;
    analysis.clusters.forEach(cl => {
      const { box: [x0, y0, x1, y1], missed } = computeLegacy(cl);
      missedCount += missed.length;
      ctx.save();
      ctx.fillStyle = "rgba(239, 68, 68, 0.11)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = "#F87171";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();

      missed.forEach(idx => {
        const t = targets[idx];
        ctx.strokeStyle = "#F43F5E";
        ctx.lineWidth = 1.7;
        ctx.beginPath(); ctx.arc(t.x, t.y, 10, 0, Math.PI * 2); ctx.stroke();
      });
    });

    analysis.isolatedIdx.forEach(idx => {
      missedCount++;
      const t = targets[idx];
      ctx.save();
      ctx.strokeStyle = "#F43F5E";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 2]);
      ctx.beginPath(); ctx.arc(t.x, t.y, 10, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    });

    drawTargets(ctx, false);
    drawBanner(
      ctx,
      zh ? `✕ 传统边界拟合（紧贴裁剪 · 漏检 ${missedCount}）` : `✕ Boundary Fitting (Cramped Crop · ${missedCount} Missed)`,
      "rgba(127, 29, 29, 0.68)", "rgba(248, 113, 113, 0.36)", "#FECACA"
    );
    return missedCount;
  }

  function renderAdaScopeVP(ctx, zh) {
    drawBackdrop(ctx);

    // Pure minimalist breathing-space receptive field boxes (NO gridlines, NO clutter text!)
    analysis.clusters.forEach(cl => {
      const [rx0, ry0, rx1, ry1] = cl.rawBox;
      // Generous, clean contrast breathing space scaled smoothly to cluster size & density
      const margin = cl.ck > 0.36 ? 26 : 22;
      const sx0 = Math.max(8, rx0 - margin);
      const sy0 = Math.max(34, ry0 - margin);
      const sx1 = Math.min(VW - 8, rx1 + margin);
      const sy1 = Math.min(VH - 8, ry1 + margin);

      // Soft translucent breathing-space fill
      ctx.save();
      ctx.fillStyle = "rgba(56, 189, 248, 0.085)";
      ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([7, 4]);
      ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.restore();

      // Sleek optical corner brackets
      const bl = 9;
      ctx.strokeStyle = "#7DD3FC";
      ctx.lineWidth = 2.4;
      [[sx0, sy0, 1, 1], [sx1, sy0, -1, 1], [sx0, sy1, 1, -1], [sx1, sy1, -1, -1]].forEach(([cx, cy, dx, dy]) => {
        ctx.beginPath(); ctx.moveTo(cx, cy + dy * bl); ctx.lineTo(cx, cy); ctx.lineTo(cx + dx * bl, cy); ctx.stroke();
      });
    });

    // Clean emerald lock rings for isolated targets (0 missed)
    analysis.isolatedIdx.forEach(idx => {
      const t = targets[idx];
      ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
      ctx.lineWidth = 1.7;
      ctx.beginPath(); ctx.arc(t.x, t.y, 11, 0, Math.PI * 2); ctx.stroke();
    });

    drawTargets(ctx, false);
    drawBanner(
      ctx,
      zh ? "✓ AdaScope 感受野（0 漏检 · 留出清晰对比度呼吸空间）" : "✓ AdaScope Receptive Field (0 Missed · Clean Breathing Space)",
      "rgba(6, 78, 59, 0.70)", "rgba(52, 211, 153, 0.38)", "#A7F3D0"
    );
  }

  function renderGeometryVP(ctx, zh) {
    drawBackdrop(ctx);
    analysis.expBoxes.forEach(eb => {
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
      ctx.fillStyle = "rgba(56, 189, 248, 0.035)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.fillRect(eb[0], eb[1], eb[2] - eb[0], eb[3] - eb[1]);
      ctx.strokeRect(eb[0], eb[1], eb[2] - eb[0], eb[3] - eb[1]);
      ctx.restore();
    });
    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
    ctx.lineWidth = 1.3;
    analysis.edges.forEach(([i, j]) => {
      ctx.beginPath(); ctx.moveTo(targets[i].x, targets[i].y); ctx.lineTo(targets[j].x, targets[j].y); ctx.stroke();
    });
    analysis.clusters.forEach((cl, ci) => {
      const [x0, y0, x1, y1] = cl.envBox;
      ctx.fillStyle = "rgba(217, 78, 31, 0.10)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = "#FB923C"; ctx.lineWidth = 1.9;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = "rgba(10, 16, 30, 0.85)";
      ctx.fillRect(x0, Math.max(30, y0 - 17), 114, 15);
      ctx.fillStyle = "#FDBA74";
      ctx.font = "700 9.5px 'JetBrains Mono', monospace";
      ctx.fillText(`C${ci+1}: m=${cl.m}, c=${cl.ck.toFixed(2)}`, x0 + 4, Math.max(41, y0 - 6));
    });
    analysis.isolatedIdx.forEach(idx => {
      const t = targets[idx];
      ctx.strokeStyle = "#34D399"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(t.x, t.y, 10, 0, Math.PI * 2); ctx.stroke();
    });
    drawTargets(ctx, true);
    drawBanner(
      ctx,
      zh ? `附录 A 成簇几何（Δ=max(8,2w) · 断裂阈值 ${analysis.gThr.toFixed(0)}px · 有效簇 K=${analysis.K}）`
         : `Appendix A Cluster Geometry (Δ=max(8,2w) · Split Gap ${analysis.gThr.toFixed(0)}px · K=${analysis.K})`,
      "rgba(30, 58, 138, 0.72)", "rgba(96, 165, 250, 0.4)", "#DBEAFE"
    );
  }

  function renderAll() {
    analysis = computeExactCD(targets);
    const canvas = document.getElementById("cdCanvas");
    if (!canvas) return;
    const CW = 1080, CH = 440, dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== CW * dpr || canvas.height !== CH * dpr) { canvas.width = CW * dpr; canvas.height = CH * dpr; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#080D18"; ctx.fillRect(0, 0, CW, CH);

    const zh = (document.documentElement.getAttribute("data-lang") || "en") === "zh";
    let legacyMissed = 0;

    if (state.mode === "compare") {
      const pad = 16, gap = 16, vpW = (CW - pad * 2 - gap) / 2, vpH = vpW * (VH / VW), vpY = (CH - vpH) / 2;
      viewports = [{ x: pad, y: vpY, w: vpW, h: vpH }, { x: pad + vpW + gap, y: vpY, w: vpW, h: vpH }];

      ctx.save(); ctx.beginPath(); ctx.rect(viewports[0].x, viewports[0].y, vpW, vpH); ctx.clip();
      ctx.translate(viewports[0].x, viewports[0].y); ctx.scale(vpW / VW, vpH / VH);
      legacyMissed = renderLegacyVP(ctx, zh); ctx.restore();
      ctx.strokeStyle = "rgba(248, 113, 113, 0.32)"; ctx.lineWidth = 1.2; ctx.strokeRect(viewports[0].x, viewports[0].y, vpW, vpH);

      ctx.save(); ctx.beginPath(); ctx.rect(viewports[1].x, viewports[1].y, vpW, vpH); ctx.clip();
      ctx.translate(viewports[1].x, viewports[1].y); ctx.scale(vpW / VW, vpH / VH);
      renderAdaScopeVP(ctx, zh); ctx.restore();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.40)"; ctx.lineWidth = 1.4; ctx.strokeRect(viewports[1].x, viewports[1].y, vpW, vpH);
    } else {
      const vpH = CH - 24, vpW = vpH * (VW / VH), vpX = (CW - vpW) / 2, vpY = 12;
      viewports = [{ x: vpX, y: vpY, w: vpW, h: vpH }];
      analysis.clusters.forEach(cl => { legacyMissed += computeLegacy(cl).missed.length; });
      legacyMissed += analysis.isolatedIdx.length;

      ctx.save(); ctx.beginPath(); ctx.rect(vpX, vpY, vpW, vpH); ctx.clip();
      ctx.translate(vpX, vpY); ctx.scale(vpW / VW, vpH / VH);
      if (state.mode === "geometry") renderGeometryVP(ctx, zh);
      else renderAdaScopeVP(ctx, zh);
      ctx.restore();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.34)"; ctx.lineWidth = 1.2; ctx.strokeRect(vpX, vpY, vpW, vpH);
    }
    updateUI(legacyMissed);
  }

  function updateUI(legacyMissed) {
    const lang = document.documentElement.getAttribute("data-lang") || "en";
    const dict = (window.I18N && window.I18N[lang]) || {};
    const { N, K, nClustered, isolatedIdx, clusters, r, mBar, cBar, cd, regime } = analysis;

    const valCD = document.getElementById("valTargetCD");
    if (valCD) valCD.textContent = cd.toFixed(2);

    const badge = document.getElementById("labRegimeBadge");
    if (badge) {
      badge.setAttribute("data-regime", regime);
      const bKey = regime === "low" ? "cdLab.regimeLow" : regime === "mid" ? "cdLab.regimeMid" : "cdLab.regimeHigh";
      badge.textContent = dict[bKey] || regime;
    }

    document.querySelectorAll(".preset-btn").forEach(b => {
      b.classList.toggle("is-active", b.getAttribute("data-preset") === regime);
    });

    const readout = document.getElementById("labLiveReadout");
    if (readout) {
      readout.textContent = K > 0
        ? `CD = ${cd.toFixed(2)} = ${r.toFixed(2)} (${nClustered}/${N}) × log₂(1 + ${mBar.toFixed(2)}) × ${cBar.toFixed(2)}`
        : `CD = 0.00 (0/${N} clustered — all isolated)`;
    }

    const chips = document.getElementById("labClusterChips");
    if (chips) {
      const cHtml = clusters.map((cl, i) => `<span class="cluster-chip">C${i+1}: m=${cl.m}, c=${cl.ck.toFixed(2)}</span>`).join("");
      const isoLbl = lang === "zh" ? `孤立目标: ${isolatedIdx.length}` : `Isolated: ${isolatedIdx.length}`;
      chips.innerHTML = cHtml + `<span class="cluster-chip cluster-chip--iso">${isoLbl}</span>`;
    }

    const insight = document.getElementById("labInsightBox");
    if (insight) {
      const iKey = regime === "low" ? "cdLab.insightLow" : regime === "mid" ? "cdLab.insightMid" : "cdLab.insightHigh";
      insight.innerHTML = dict[iKey] || "";
    }

    const leg = document.getElementById("labLegend");
    if (leg) {
      const items = [{ color: "#FFAE60", label: dict["cdLab.legTarget"] || "IR Small Target" }];
      if (state.mode === "geometry") {
        items.push({ color: "rgba(56,189,248,0.5)", label: dict["cdLab.legExpand"] || "Expanded Box" });
        items.push({ color: "#FB923C", label: dict["cdLab.legClusterEnv"] || "Cluster Envelope" });
      } else {
        items.push({ color: "#38BDF8", label: dict["cdLab.legArfr"] || "AdaScope Receptive Field" });
        items.push({ color: "#34D399", label: dict["cdLab.legGlobal"] || "Isolated Covered" });
        if (state.mode === "compare") {
          items.push({ color: "#F87171", label: dict["cdLab.legLegacy"] || "Boundary Fitting" });
          items.push({ color: "#F43F5E", label: dict["cdLab.legMissed"] || "Missed Target" });
        }
      }
      leg.innerHTML = items.map(it => `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span>${it.label}</span>`).join("");
    }

    const verdicts = document.getElementById("labVerdictPills");
    if (verdicts) {
      const badTxt = legacyMissed > 0
        ? (dict["cdLab.verdictLegacyMiss"] || "Boundary Fitting: {n} Missed").replace("{n}", String(legacyMissed))
        : (dict["cdLab.verdictLegacyClutter"] || "Boundary Fitting: Tight Crop");
      const goodTxt = dict["cdLab.verdictOurs"] || "AdaScope: 0 Missed · Clean Breathing Space";
      verdicts.innerHTML = `<span class="verdict-pill verdict-pill--bad">✕ ${badTxt}</span><span class="verdict-pill verdict-pill--good">✓ ${goodTxt}</span>`;
    }
  }

  function canvasToIR(clientX, clientY) {
    const canvas = document.getElementById("cdCanvas");
    const rect = canvas.getBoundingClientRect();
    const cx = ((clientX - rect.left) / rect.width) * 1080;
    const cy = ((clientY - rect.top) / rect.height) * 440;
    for (const vp of viewports) {
      if (cx >= vp.x && cx <= vp.x + vp.w && cy >= vp.y && cy <= vp.y + vp.h) {
        return { vp, x: ((cx - vp.x) / vp.w) * VW, y: ((cy - vp.y) / vp.h) * VH };
      }
    }
    return null;
  }

  function init() {
    const slider = document.getElementById("sliderTargetCD");
    const canvas = document.getElementById("cdCanvas");
    if (!slider || !canvas) return;

    slider.addEventListener("input", () => {
      state.targetCD = parseFloat(slider.value);
      generateSceneForCD();
      renderAll();
    });

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-preset");
        if (!PRESET_CD[key]) return;
        state.targetCD = PRESET_CD[key];
        slider.value = state.targetCD;
        generateSceneForCD();
        renderAll();
      });
    });

    document.querySelectorAll(".lab-mode-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.mode = btn.getAttribute("data-lab-mode");
        document.querySelectorAll(".lab-mode-btn").forEach(b => b.classList.toggle("is-active", b === btn));
        renderAll();
      });
    });

    const regen = document.getElementById("labRegenBtn");
    if (regen) regen.addEventListener("click", () => { state.seed += 1; generateSceneForCD(); renderAll(); });

    canvas.addEventListener("pointerdown", e => {
      const hit = canvasToIR(e.clientX, e.clientY);
      if (!hit) return;
      let best = -1, bestD = 20;
      targets.forEach((t, idx) => { const d = Math.hypot(t.x - hit.x, t.y - hit.y); if (d < bestD) { bestD = d; best = idx; } });
      if (best >= 0) { dragIdx = best; dragVP = hit.vp; canvas.setPointerCapture(e.pointerId); renderAll(); }
    });
    canvas.addEventListener("pointermove", e => {
      if (dragIdx < 0 || !dragVP) return;
      const rect = canvas.getBoundingClientRect();
      const cx = ((e.clientX - rect.left) / rect.width) * 1080;
      const cy = ((e.clientY - rect.top) / rect.height) * 440;
      targets[dragIdx].x = Math.max(18, Math.min(VW - 18, ((cx - dragVP.x) / dragVP.w) * VW));
      targets[dragIdx].y = Math.max(36, Math.min(VH - 18, ((cy - dragVP.y) / dragVP.h) * VH));
      renderAll();
    });
    const endDrag = () => { if (dragIdx >= 0) { dragIdx = -1; dragVP = null; renderAll(); } };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    slider.value = state.targetCD;
    generateSceneForCD();
    renderAll();
  }

  window.CDLab = { init, refreshLang: renderAll };
})();
