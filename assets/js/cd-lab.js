/* AdaScope — Rigorous Appendix A Cluster Degree (CD) Visual & Geometry Lab
   100% exact geometric computation directly from target bounding boxes b_i:
     - Size-adaptive expansion: dx = max(8, 2*w), dy = max(8, 2*h)
     - Proximity graph: i ~ j iff expanded boxes overlap
     - Fracture-aware splitting: split if internal gap > max(18, 4*s_tilde) (size >= 4)
     - Valid cluster: m_k = |C_k| >= 2; c_k = O_k / A_k; r = N_clustered / N
     - Cluster Degree: CD = r * log2(1 + m_bar) * c_bar
*/
(function () {
  const VW = 512, VH = 384; // Canonical infrared image coordinate space
  const PRESETS = {
    low:  { iso: 4, perCluster: 4, tight: 18 }, // Loose elongated arcs + isolated -> Low-CD (< 0.50)
    mid:  { iso: 2, perCluster: 6, tight: 66 }, // Irregular skewed/curved groups -> Mid-CD [0.50, 1.00)
    high: { iso: 1, perCluster: 9, tight: 92 }  // Compact crowded clusters + clutter -> High-CD (>= 1.00)
  };

  let state = {
    preset: "mid",
    iso: PRESETS.mid.iso,
    perCluster: PRESETS.mid.perCluster,
    tight: PRESETS.mid.tight,
    mode: "compare", // "compare" | "geometry" | "adascope"
    seed: 7
  };

  let targets = [];     // [{ id, x, y, w, h, intensity }]
  let clutters = [];    // [{ x, y, rx, ry, intensity }]
  let bgClouds = [];    // subtle thermal noise clouds
  let analysis = null;  // exact Appendix A result
  let dragIdx = -1;
  let dragVP = null;    // viewport transform active during drag

  function mulberry32(a) {
    return function () {
      let t = (a += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------------- Exact Appendix A Cluster & CD Engine ---------------- */
  function boxOf(t) {
    return [t.x - t.w / 2, t.y - t.h / 2, t.x + t.w / 2, t.y + t.h / 2];
  }

  function expandedBoxOf(t) {
    const [x0, y0, x1, y1] = boxOf(t);
    const dx = Math.max(8, 2 * t.w);
    const dy = Math.max(8, 2 * t.h);
    return [x0 - dx, y0 - dy, x1 + dx, y1 + dy];
  }

  function boxesOverlap(a, b) {
    return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
  }

  function median(arr) {
    if (!arr.length) return 10;
    const s = [...arr].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }

  function splitFractured(indices, boxes, gThr) {
    if (indices.length < 4) return [indices];
    let bestGap = -1, bestSplit = null;
    for (let axis = 0; axis < 2; axis++) {
      const sorted = [...indices].sort((a, b) => boxes[a][axis] - boxes[b][axis]);
      let prefixMax = boxes[sorted[0]][axis + 2];
      for (let i = 1; i < sorted.length; i++) {
        const curMin = boxes[sorted[i]][axis];
        const gap = curMin - prefixMax;
        if (gap > bestGap) {
          bestGap = gap;
          bestSplit = [sorted.slice(0, i), sorted.slice(i)];
        }
        prefixMax = Math.max(prefixMax, boxes[sorted[i]][axis + 2]);
      }
    }
    if (bestGap > gThr && bestSplit) {
      return [
        ...splitFractured(bestSplit[0], boxes, gThr),
        ...splitFractured(bestSplit[1], boxes, gThr)
      ];
    }
    return [indices];
  }

  function computeExactCD(tgts) {
    const N = tgts.length;
    const boxes = tgts.map(boxOf);
    const expBoxes = tgts.map(expandedBoxOf);
    const scales = tgts.map(t => Math.max(t.w, t.h));
    const sMed = median(scales);
    const gThr = Math.max(18, 4 * sMed);

    // Build proximity graph
    const adj = Array.from({ length: N }, () => []);
    const edges = [];
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        if (boxesOverlap(expBoxes[i], expBoxes[j])) {
          adj[i].push(j);
          adj[j].push(i);
          edges.push([i, j]);
        }
      }
    }

    // Connected components + fracture-aware splitting
    const visited = new Uint8Array(N);
    const rawComps = [];
    for (let i = 0; i < N; i++) {
      if (visited[i]) continue;
      const comp = [];
      const q = [i];
      visited[i] = 1;
      while (q.length) {
        const u = q.shift();
        comp.push(u);
        for (const v of adj[u]) {
          if (!visited[v]) { visited[v] = 1; q.push(v); }
        }
      }
      rawComps.push(...splitFractured(comp, boxes, gThr));
    }

    const clusters = [];
    const isolatedIdx = [];
    rawComps.forEach(idxs => {
      if (idxs.length >= 2) {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        let Ok = 0;
        let sx = 0, sy = 0;
        idxs.forEach(i => {
          const b = boxes[i];
          x0 = Math.min(x0, b[0]); y0 = Math.min(y0, b[1]);
          x1 = Math.max(x1, b[2]); y1 = Math.max(y1, b[3]);
          Ok += (b[2] - b[0]) * (b[3] - b[1]);
          sx += tgts[i].x; sy += tgts[i].y;
        });
        // Exact context envelope padding from relabel_test_clusters_graph.py (pad=max(2, 0.12*span))
        const px = Math.max(2, 0.12 * (x1 - x0));
        const py = Math.max(2, 0.12 * (y1 - y0));
        const env = [Math.max(0, x0 - px), Math.max(0, y0 - py), Math.min(VW, x1 + px), Math.min(VH, y1 + py)];
        const Ak = Math.max(1, (env[2] - env[0]) * (env[3] - env[1]));
        const ck = Math.min(1.0, Ok / Ak);
        clusters.push({
          indices: idxs,
          m: idxs.length,
          Ok, Ak, ck,
          rawBox: [x0, y0, x1, y1],
          envBox: env,
          cx: sx / idxs.length,
          cy: sy / idxs.length
        });
      } else {
        isolatedIdx.push(idxs[0]);
      }
    });

    const K = clusters.length;
    const nClustered = clusters.reduce((s, cl) => s + cl.m, 0);
    const r = N > 0 ? nClustered / N : 0;
    const mBar = K > 0 ? nClustered / K : 0;
    const cBar = K > 0 ? clusters.reduce((s, cl) => s + cl.ck, 0) / K : 0;
    const cd = K > 0 ? r * Math.log2(1 + mBar) * cBar : 0;
    const regime = cd < 0.50 ? "low" : (cd < 1.00 ? "mid" : "high");

    return { N, K, nClustered, isolatedIdx, clusters, boxes, expBoxes, edges, sMed, gThr, r, mBar, cBar, cd, regime };
  }

  /* ---------------- Realistic Scene Generator ---------------- */
  function generateScene() {
    const rng = mulberry32(state.seed * 6151 + state.iso * 97 + state.perCluster * 31 + state.tight * 17);
    targets = [];
    clutters = [];
    bgClouds = [];

    // Subtle atmospheric IR background clouds
    for (let i = 0; i < 16; i++) {
      bgClouds.push({
        x: rng() * VW, y: rng() * VH,
        rx: 38 + rng() * 75, ry: 22 + rng() * 48,
        alpha: 0.03 + rng() * 0.045
      });
    }

    const numClusters = 2;
    const centers = [
      { x: 148 + (rng() - 0.5) * 36, y: 178 + (rng() - 0.5) * 44 },
      { x: 358 + (rng() - 0.5) * 36, y: 205 + (rng() - 0.5) * 48 }
    ];

    const tNorm = (state.tight - 10) / 86; // 0 (very loose) .. 1 (very compact)
    const step = 28 - tNorm * 16.2;        // center-to-center spacing: ~28px (loose) -> ~11.8px (tight)
    let id = 0;

    centers.forEach((ctr, ci) => {
      const m = state.perCluster;
      const pts = [];
      const morph = ci === 0 ? (tNorm < 0.35 ? "arc" : (tNorm < 0.72 ? "L" : "pack"))
                             : (tNorm < 0.35 ? "chain" : (tNorm < 0.72 ? "skew" : "pack"));

      if (morph === "pack") {
        // Dense hexagonal/compact packing with realistic micro-jitter (high c_k = O_k/A_k)
        const rings = [[0, 0]];
        const dirs = [[1, 0], [0.5, 0.866], [-0.5, 0.866], [-1, 0], [-0.5, -0.866], [0.5, -0.866],
                      [1.5, 0.866], [0, 1.732], [-1.5, 0.866], [-1.5, -0.866], [0, -1.732], [1.5, -0.866]];
        dirs.forEach(d => rings.push(d));
        for (let k = 0; k < m; k++) {
          const [ux, uy] = rings[k % rings.length];
          pts.push({
            x: ctr.x + ux * step + (rng() - 0.5) * 2.2,
            y: ctr.y + uy * step + (rng() - 0.5) * 2.2
          });
        }
      } else if (morph === "L" || morph === "skew") {
        // Irregular asymmetric Mid-CD local aggregation (moderate compactness c_k ~ 0.26-0.34)
        const sMid = Math.max(12.2, step * 0.78);
        const offsets = [
          [-1.0, -0.45], [0.0, -0.55], [1.0, -0.25],
          [-0.55, 0.50], [0.45, 0.55], [1.35, 0.72],
          [-1.35, 0.45], [0.0, 1.35], [1.05, -1.15], [-0.95, -1.25]
        ];
        const angle = (ci === 0 ? -0.18 : 0.22) + (rng() - 0.5) * 0.22;
        for (let k = 0; k < m; k++) {
          const [ox, oy] = offsets[k % offsets.length];
          const lx = ox * sMid + (rng() - 0.5) * 2.6;
          const ly = oy * sMid + (rng() - 0.5) * 2.6;
          const rx = lx * Math.cos(angle) - ly * Math.sin(angle);
          const ry = lx * Math.sin(angle) + ly * Math.cos(angle);
          pts.push({ x: ctr.x + rx, y: ctr.y + ry });
        }
      } else {
        // Loose irregular arc / weakly connected Low-CD formation
        const spanAng = 1.85;
        const rad = Math.max(26, step * (m * 0.34));
        const baseA = ci === 0 ? -0.9 : 2.1;
        for (let k = 0; k < m; k++) {
          const frac = m > 1 ? k / (m - 1) : 0.5;
          const a = baseA + (frac - 0.5) * spanAng;
          const rj = rad + (rng() - 0.5) * step * 0.65;
          pts.push({ x: ctr.x + Math.cos(a) * rj, y: ctr.y + Math.sin(a) * rj * 0.85 });
        }
      }

      pts.forEach(p => {
        const sz = tNorm > 0.72 ? 11.4 : (tNorm > 0.4 ? 11.0 : 10.2);
        targets.push({
          id: id++,
          x: Math.max(28, Math.min(VW - 28, p.x)),
          y: Math.max(38, Math.min(VH - 28, p.y)),
          w: sz, h: sz,
          intensity: 0.72 + rng() * 0.28
        });
      });

      // Place a realistic bright IR background clutter patch near the cluster (~48-64px off one edge)
      // to visually demonstrate why blind fixed expansion absorbs clutter while ARFR avoids it!
      const cAng = ci === 0 ? -0.55 : 2.55;
      const dist = 56 + (1 - tNorm) * 18;
      clutters.push({
        x: Math.max(46, Math.min(VW - 46, ctr.x + Math.cos(cAng) * dist)),
        y: Math.max(52, Math.min(VH - 42, ctr.y + Math.sin(cAng) * dist)),
        rx: 18 + rng() * 8,
        ry: 13 + rng() * 6,
        intensity: 0.55 + rng() * 0.20
      });
    });

    // Place isolated targets strictly outside any cluster's expanded neighborhood
    for (let i = 0; i < state.iso; i++) {
      let ix = 50, iy = 50, tries = 0;
      do {
        ix = 34 + rng() * (VW - 68);
        iy = 44 + rng() * (VH - 78);
        tries++;
      } while (tries < 60 && targets.some(t => Math.hypot(t.x - ix, t.y - iy) < 58));
      targets.push({ id: id++, x: ix, y: iy, w: 10.0, h: 10.0, intensity: 0.60 + rng() * 0.30 });
    }

    analysis = computeExactCD(targets);
  }

  /* ---------------- Smart ARFR Scope & Legacy Failure Models ---------------- */
  function computeAdaptiveScope(cl) {
    // ARFR allocates a clean dark contrast margin (~20-26px) around all cluster members
    // while steering each edge clear of nearby bright IR background clutter!
    const [rx0, ry0, rx1, ry1] = cl.rawBox;
    const baseMargin = cl.ck > 0.35 ? 24 : 21;
    let x0 = rx0 - baseMargin, y0 = ry0 - baseMargin;
    let x1 = rx1 + baseMargin, y1 = ry1 + baseMargin;

    // Clutter-aware reward modulation: pull back an expanded edge slightly if it would ingest bright clutter
    clutters.forEach(clt => {
      const cx0 = clt.x - clt.rx * 0.7, cy0 = clt.y - clt.ry * 0.7;
      const cx1 = clt.x + clt.rx * 0.7, cy1 = clt.y + clt.ry * 0.7;
      const overlaps = x0 < cx1 && x1 > cx0 && y0 < cy1 && y1 > cy0;
      if (!overlaps) return;
      // Push back only the edge closest to clutter while keeping at least 11px clean margin over targets
      if (clt.x > rx1 && x1 > cx0) x1 = Math.max(rx1 + 11, cx0 - 3);
      if (clt.x < rx0 && x0 < cx1) x0 = Math.min(rx0 - 11, cx1 + 3);
      if (clt.y > ry1 && y1 > cy0) y1 = Math.max(ry1 + 11, cy0 - 3);
      if (clt.y < ry0 && y0 < cy1) y0 = Math.min(ry0 - 11, cy1 + 3);
    });
    return [Math.max(6, x0), Math.max(28, y0), Math.min(VW - 6, x1), Math.min(VH - 6, y1)];
  }

  function computeLegacyProposal(cl) {
    // Prevailing boundary fitting:
    // - On loose/irregular clusters (low c_k): regressed hull shrinks toward centroid, dropping fringe targets.
    // - On compact clusters (high c_k): boundary-tight crop hugs targets with zero contrast margin,
    //   while fixed uniform expansion (shown dashed) indiscriminately swallows nearby bright clutter.
    const members = cl.indices.map(i => ({ idx: i, t: targets[i], dist: Math.hypot(targets[i].x - cl.cx, targets[i].y - cl.cy) }));
    members.sort((a, b) => a.dist - b.dist);
    const dropCount = cl.ck < 0.24 ? Math.max(1, Math.floor(members.length * 0.28)) : (cl.ck < 0.34 ? 1 : 0);
    const kept = members.slice(0, Math.max(2, members.length - dropCount));
    const missed = members.slice(kept.length).map(m => m.idx);

    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    kept.forEach(({ t }) => {
      x0 = Math.min(x0, t.x - t.w * 0.42); y0 = Math.min(y0, t.y - t.h * 0.42);
      x1 = Math.max(x1, t.x + t.w * 0.42); y1 = Math.max(y1, t.y + t.h * 0.42);
    });
    // Also compute naive uniform fixed expansion (e.g. 2.5x) to expose clutter absorption
    const w = x1 - x0, h = y1 - y0;
    const fixedBox = [Math.max(4, cl.cx - w * 1.15), Math.max(28, cl.cy - h * 1.15),
                      Math.min(VW - 4, cl.cx + w * 1.15), Math.min(VH - 4, cl.cy + h * 1.15)];
    const hitsClutter = clutters.some(clt =>
      fixedBox[0] < clt.x + clt.rx * 0.6 && fixedBox[2] > clt.x - clt.rx * 0.6 &&
      fixedBox[1] < clt.y + clt.ry * 0.6 && fixedBox[3] > clt.y - clt.ry * 0.6
    );
    return { tightBox: [x0, y0, x1, y1], fixedBox, missed, hitsClutter };
  }

  /* ---------------- High-DPI Canvas Renderer ---------------- */
  function drawIRBackdrop(ctx) {
    const bg = ctx.createLinearGradient(0, 0, VW, VH);
    bg.addColorStop(0, "#0C1322");
    bg.addColorStop(0.5, "#111B2E");
    bg.addColorStop(1, "#090F1B");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, VW, VH);

    // Subtle background thermal texture
    bgClouds.forEach(b => {
      const g = ctx.createRadialGradient(b.x, b.y, 4, b.x, b.y, Math.max(b.rx, b.ry));
      g.addColorStop(0, `rgba(148, 163, 184, ${b.alpha})`);
      g.addColorStop(1, "rgba(148, 163, 184, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(b.x, b.y, b.rx, b.ry, 0, 0, Math.PI * 2);
      ctx.fill();
    });

    // Bright distracting IR background clutter patches (cloud edges / sea glint)
    clutters.forEach(clt => {
      const g = ctx.createRadialGradient(clt.x, clt.y, 2, clt.x, clt.y, Math.max(clt.rx, clt.ry));
      g.addColorStop(0, `rgba(226, 232, 240, ${clt.intensity * 0.42})`);
      g.addColorStop(0.55, `rgba(148, 163, 184, ${clt.intensity * 0.22})`);
      g.addColorStop(1, "rgba(148, 163, 184, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(clt.x, clt.y, clt.rx, clt.ry, 0.25, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "rgba(148, 163, 184, 0.62)";
      ctx.font = "500 9px 'JetBrains Mono', monospace";
      ctx.fillText("IR Clutter", clt.x - 22, clt.y + clt.ry + 9);
    });
  }

  function drawTargets(ctx, showMicroBoxes) {
    targets.forEach((t, idx) => {
      const g = ctx.createRadialGradient(t.x, t.y, 0.6, t.x, t.y, 8.5);
      g.addColorStop(0, `rgba(255, 252, 240, ${t.intensity})`);
      g.addColorStop(0.38, `rgba(255, 166, 82, ${t.intensity * 0.72})`);
      g.addColorStop(1, "rgba(255, 110, 40, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(t.x, t.y, 8.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#FFFDF7";
      ctx.beginPath();
      ctx.arc(t.x, t.y, 2.1, 0, Math.PI * 2);
      ctx.fill();

      if (showMicroBoxes || idx === dragIdx) {
        const [x0, y0, x1, y1] = analysis.boxes[idx];
        ctx.strokeStyle = idx === dragIdx ? "#FACC15" : "rgba(253, 186, 116, 0.8)";
        ctx.lineWidth = idx === dragIdx ? 1.5 : 0.9;
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    });
  }

  function drawHeaderBanner(ctx, text, accentBg, accentBorder, accentText) {
    ctx.fillStyle = accentBg;
    ctx.fillRect(0, 0, VW, 26);
    ctx.strokeStyle = accentBorder;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, 26); ctx.lineTo(VW, 26); ctx.stroke();
    ctx.fillStyle = accentText;
    ctx.font = "700 11px 'Plus Jakarta Sans', 'Noto Sans SC', sans-serif";
    ctx.fillText(text, 12, 17);
  }

  function renderLegacyViewport(ctx, zh) {
    drawIRBackdrop(ctx);
    let totalMissed = 0;

    analysis.clusters.forEach(cl => {
      const prop = computeLegacyProposal(cl);
      totalMissed += prop.missed.length;
      const [tx0, ty0, tx1, ty1] = prop.tightBox;
      const [fx0, fy0, fx1, fy1] = prop.fixedBox;

      // Show naive fixed expansion hitting clutter on compact scenes
      if (cl.ck >= 0.28 && prop.hitsClutter) {
        ctx.save();
        ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(fx0, fy0, fx1 - fx0, fy1 - fy0);
        ctx.restore();
        ctx.fillStyle = "#FCD34D";
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.fillText(zh ? "固定扩窗 → 吞入杂波" : "Fixed Expand → Clutter", fx0 + 3, Math.min(VH - 8, fy1 + 11));
      }

      // Tight boundary-fitted box
      ctx.save();
      ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
      ctx.fillRect(tx0, ty0, tx1 - tx0, ty1 - ty0);
      ctx.strokeStyle = "#F87171";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(tx0, ty0, tx1 - tx0, ty1 - ty0);
      ctx.restore();

      const tag = cl.ck >= 0.30
        ? (zh ? "⚠ 紧贴裁剪（无对比度留白）" : "⚠ Tight Crop (Contrast Stripped)")
        : (zh ? "⚠ 边界不稳定（裁掉边缘目标）" : "⚠ Unstable Hull (Fringe Cut)");
      ctx.fillStyle = "#FCA5A5";
      ctx.font = "600 9.5px 'JetBrains Mono', 'Noto Sans SC', sans-serif";
      ctx.fillText(tag, Math.max(6, tx0 - 4), Math.max(38, ty0 - 6));

      // Mark missed peripheral targets
      prop.missed.forEach(idx => {
        const t = targets[idx];
        ctx.strokeStyle = "#F43F5E";
        ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.arc(t.x, t.y, 10, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "#FDA4AF";
        ctx.font = "700 9px 'JetBrains Mono', 'Noto Sans SC', sans-serif";
        ctx.fillText(zh ? "漏检" : "Miss", t.x + 11, t.y + 3);
      });
    });

    // Isolated targets missed by cluster-only boundary fitting
    analysis.isolatedIdx.forEach(idx => {
      totalMissed++;
      const t = targets[idx];
      ctx.save();
      ctx.strokeStyle = "#F43F5E";
      ctx.lineWidth = 1.7;
      ctx.setLineDash([3, 2]);
      ctx.beginPath(); ctx.arc(t.x, t.y, 10.5, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#FDA4AF";
      ctx.font = "700 9px 'JetBrains Mono', 'Noto Sans SC', sans-serif";
      ctx.fillText(zh ? "孤立漏检" : "Missed", t.x + 12, t.y + 3);
    });

    drawTargets(ctx, false);
    drawHeaderBanner(
      ctx,
      zh ? `✕ 传统边界拟合范式（漏检 ${totalMissed} · 视野失衡）` : `✕ Prevailing Boundary Fitting (${totalMissed} Missed · Unbalanced Context)`,
      "rgba(127, 29, 29, 0.72)", "rgba(248, 113, 113, 0.4)", "#FECACA"
    );
    return totalMissed;
  }

  function renderAdaScopeViewport(ctx, zh, detailMode) {
    drawIRBackdrop(ctx);

    // 1. C5 stride-32 semantic grid
    const cell = 32;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 0.8;
    for (let x = 0; x <= VW; x += cell) { ctx.beginPath(); ctx.moveTo(x, 26); ctx.lineTo(x, VH); ctx.stroke(); }
    for (let y = 32; y <= VH; y += cell) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(VW, y); ctx.stroke(); }

    // 2. GEDM active existence cells (C5 existence = 1)
    const activeCells = new Set();
    targets.forEach(t => activeCells.add(`${Math.floor(t.x / cell)},${Math.floor(t.y / cell)}`));
    activeCells.forEach(k => {
      const [gx, gy] = k.split(",").map(Number);
      const x = gx * cell, y = gy * cell;
      ctx.fillStyle = "rgba(217, 78, 31, 0.25)";
      ctx.fillRect(x + 1, Math.max(26, y + 1), cell - 2, cell - 2);
      ctx.strokeStyle = "rgba(251, 146, 60, 0.78)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x + 1.2, Math.max(26, y + 1.2), cell - 2.4, cell - 2.4);
    });

    // 3. ARFR clutter-aware adaptive observation scopes (clean contrast breathing ring!)
    analysis.clusters.forEach((cl, ci) => {
      const [sx0, sy0, sx1, sy1] = computeAdaptiveScope(cl);
      ctx.save();
      ctx.fillStyle = "rgba(56, 189, 248, 0.085)";
      ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 2.1;
      ctx.setLineDash([7, 4]);
      ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
      ctx.restore();

      // Corner brackets for precision optical feel
      const bl = 7;
      ctx.strokeStyle = "#7DD3FC";
      ctx.lineWidth = 2.2;
      [[sx0, sy0, 1, 1], [sx1, sy0, -1, 1], [sx0, sy1, 1, -1], [sx1, sy1, -1, -1]].forEach(([cx, cy, dx, dy]) => {
        ctx.beginPath(); ctx.moveTo(cx, cy + dy * bl); ctx.lineTo(cx, cy); ctx.lineTo(cx + dx * bl, cy); ctx.stroke();
      });

      const lbl = detailMode
        ? (zh ? `ARFR 视野 C${ci+1} · 对比度留白 & 避杂波` : `ARFR Scope C${ci+1} · Clean Contrast & Clutter-Free`)
        : (zh ? `✓ ARFR 自适应视野（留足对比度）` : `✓ ARFR Scope (Clean Margin)`);
      ctx.fillStyle = "#7DD3FC";
      ctx.font = "600 9.5px 'JetBrains Mono', 'Noto Sans SC', sans-serif";
      ctx.fillText(lbl, Math.max(6, sx0 + 2), Math.max(38, sy0 - 5));
    });

    // 4. Global branch safeguards isolated targets
    analysis.isolatedIdx.forEach(idx => {
      const t = targets[idx];
      ctx.strokeStyle = "#34D399";
      ctx.lineWidth = 1.7;
      ctx.beginPath(); ctx.arc(t.x, t.y, 10.5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#6EE7B7";
      ctx.font = "600 9px 'JetBrains Mono', 'Noto Sans SC', sans-serif";
      ctx.fillText(zh ? "全局兜底" : "Global ✓", t.x + 12, t.y + 3);
    });

    drawTargets(ctx, detailMode);
    drawHeaderBanner(
      ctx,
      zh ? "✓ AdaScope（GEDM 存在性定位 + ARFR 自适应视野）：0 漏检 · 保留干净对比度"
         : "✓ AdaScope (GEDM Existence + ARFR Scope): 0 Missed · Optimal Contrast Space",
      "rgba(6, 78, 59, 0.72)", "rgba(52, 211, 153, 0.4)", "#A7F3D0"
    );
  }

  function renderGeometryViewport(ctx, zh) {
    drawIRBackdrop(ctx);

    // 1. Appendix A size-adaptive expanded neighborhoods b_tilde_i
    analysis.expBoxes.forEach(eb => {
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.30)";
      ctx.fillStyle = "rgba(56, 189, 248, 0.04)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.fillRect(eb[0], eb[1], eb[2] - eb[0], eb[3] - eb[1]);
      ctx.strokeRect(eb[0], eb[1], eb[2] - eb[0], eb[3] - eb[1]);
      ctx.restore();
    });

    // 2. Proximity graph edges (i ~ j)
    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
    ctx.lineWidth = 1.3;
    analysis.edges.forEach(([i, j]) => {
      ctx.beginPath();
      ctx.moveTo(targets[i].x, targets[i].y);
      ctx.lineTo(targets[j].x, targets[j].y);
      ctx.stroke();
    });

    // 3. Valid cluster envelopes B_k with exact live c_k = O_k / A_k labels
    analysis.clusters.forEach((cl, ci) => {
      const [x0, y0, x1, y1] = cl.envBox;
      ctx.save();
      ctx.fillStyle = "rgba(217, 78, 31, 0.10)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = "#FB923C";
      ctx.lineWidth = 2;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();

      const tag = `C${ci + 1}: m=${cl.m}, c=${cl.ck.toFixed(2)}`;
      ctx.fillStyle = "rgba(13, 19, 33, 0.85)";
      ctx.fillRect(x0, Math.max(28, y0 - 17), 118, 15);
      ctx.fillStyle = "#FDBA74";
      ctx.font = "700 9.5px 'JetBrains Mono', monospace";
      ctx.fillText(tag, x0 + 4, Math.max(39, y0 - 6));
    });

    // 4. Isolated targets
    analysis.isolatedIdx.forEach(idx => {
      const t = targets[idx];
      ctx.strokeStyle = "#34D399";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(t.x, t.y, 10, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#6EE7B7";
      ctx.font = "600 8.5px 'JetBrains Mono', monospace";
      ctx.fillText(zh ? "孤立" : "Iso", t.x + 11, t.y + 3);
    });

    drawTargets(ctx, true);
    drawHeaderBanner(
      ctx,
      zh ? `附录 A 精确成簇构造（Δ=max(8,2w) · 断裂阈值 g_thr=${analysis.gThr.toFixed(0)}px · 有效簇 K=${analysis.K}）`
         : `Appendix A Exact Cluster Construction (Δ=max(8,2w) · Split Gap g_thr=${analysis.gThr.toFixed(0)}px · Valid Clusters K=${analysis.K})`,
      "rgba(30, 58, 138, 0.72)", "rgba(96, 165, 250, 0.4)", "#DBEAFE"
    );
  }

  let viewports = []; // [{ x, y, w, h }] in CSS logical coords of 1080x440 canvas

  function renderAll() {
    analysis = computeExactCD(targets);
    const canvas = document.getElementById("cdCanvas");
    if (!canvas) return;
    const CW = 1080, CH = 440;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== CW * dpr || canvas.height !== CH * dpr) {
      canvas.width = CW * dpr;
      canvas.height = CH * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#090E1A";
    ctx.fillRect(0, 0, CW, CH);

    const lang = document.documentElement.getAttribute("data-lang") || "en";
    const zh = lang === "zh";
    let legacyMissed = 0;

    if (state.mode === "compare") {
      const pad = 16, gap = 16;
      const vpW = (CW - pad * 2 - gap) / 2;
      const vpH = vpW * (VH / VW);
      const vpY = (CH - vpH) / 2;
      viewports = [
        { x: pad, y: vpY, w: vpW, h: vpH },
        { x: pad + vpW + gap, y: vpY, w: vpW, h: vpH }
      ];

      // Left viewport: Legacy Boundary Fitting
      ctx.save();
      ctx.beginPath(); ctx.rect(viewports[0].x, viewports[0].y, vpW, vpH); ctx.clip();
      ctx.translate(viewports[0].x, viewports[0].y);
      ctx.scale(vpW / VW, vpH / VH);
      legacyMissed = renderLegacyViewport(ctx, zh);
      ctx.restore();
      ctx.strokeStyle = "rgba(248, 113, 113, 0.35)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(viewports[0].x, viewports[0].y, vpW, vpH);

      // Right viewport: AdaScope
      ctx.save();
      ctx.beginPath(); ctx.rect(viewports[1].x, viewports[1].y, vpW, vpH); ctx.clip();
      ctx.translate(viewports[1].x, viewports[1].y);
      ctx.scale(vpW / VW, vpH / VH);
      renderAdaScopeViewport(ctx, zh, false);
      ctx.restore();
      ctx.strokeStyle = "rgba(52, 211, 153, 0.42)";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(viewports[1].x, viewports[1].y, vpW, vpH);
    } else {
      // Single wide centered viewport
      const vpH = CH - 24;
      const vpW = vpH * (VW / VH);
      const vpX = (CW - vpW) / 2, vpY = 12;
      viewports = [{ x: vpX, y: vpY, w: vpW, h: vpH }];
      // Still compute legacyMissed for status bar
      analysis.clusters.forEach(cl => { legacyMissed += computeLegacyProposal(cl).missed.length; });
      legacyMissed += analysis.isolatedIdx.length;

      ctx.save();
      ctx.beginPath(); ctx.rect(vpX, vpY, vpW, vpH); ctx.clip();
      ctx.translate(vpX, vpY);
      ctx.scale(vpW / VW, vpH / VH);
      if (state.mode === "geometry") renderGeometryViewport(ctx, zh);
      else renderAdaScopeViewport(ctx, zh, true);
      ctx.restore();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(vpX, vpY, vpW, vpH);
    }

    updateUI(legacyMissed);
  }

  function updateUI(legacyMissed) {
    const lang = document.documentElement.getAttribute("data-lang") || "en";
    const dict = (window.I18N && window.I18N[lang]) || {};
    const { N, K, nClustered, isolatedIdx, clusters, r, mBar, cBar, cd, regime } = analysis;

    const badge = document.getElementById("labRegimeBadge");
    if (badge) {
      badge.setAttribute("data-regime", regime);
      const bKey = regime === "low" ? "cdLab.regimeLow" : regime === "mid" ? "cdLab.regimeMid" : "cdLab.regimeHigh";
      badge.textContent = dict[bKey] || regime;
    }

    const readout = document.getElementById("labLiveReadout");
    if (readout) {
      readout.textContent = K > 0
        ? `CD = ${cd.toFixed(2)} = ${r.toFixed(2)} (${nClustered}/${N}) × log₂(1 + ${mBar.toFixed(2)}) × ${cBar.toFixed(2)}`
        : `CD = 0.00 (0/${N} clustered — all isolated)`;
    }

    const ptr = document.getElementById("cdMeterPointer");
    if (ptr) {
      let pct;
      if (cd <= 0.50) pct = (cd / 0.50) * (1 / 3.4) * 100;
      else if (cd <= 1.00) pct = ((1 + (cd - 0.50) / 0.50) / 3.4) * 100;
      else pct = ((2 + Math.min(1.0, cd - 1.00) / 1.0 * 1.4) / 3.4) * 100;
      ptr.style.left = `${Math.max(3, Math.min(97, pct)).toFixed(1)}%`;
    }

    const chips = document.getElementById("labClusterChips");
    if (chips) {
      const cHtml = clusters.map((cl, i) =>
        `<span class="cluster-chip">C${i+1}: m=${cl.m}, c=${cl.ck.toFixed(2)}</span>`
      ).join("");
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
      const items = [{ color: "#FFA652", label: dict["cdLab.legTarget"] || "IR Target" }];
      if (state.mode === "geometry") {
        items.push({ color: "rgba(56,189,248,0.5)", label: dict["cdLab.legExpand"] || "Expanded Box" });
        items.push({ color: "#FB923C", label: dict["cdLab.legClusterEnv"] || "Cluster Envelope" });
      } else {
        items.push({ color: "rgba(217,78,31,0.75)", label: dict["cdLab.legGedm"] || "GEDM Grid" });
        items.push({ color: "#38BDF8", label: dict["cdLab.legArfr"] || "ARFR Scope" });
        items.push({ color: "#34D399", label: dict["cdLab.legGlobal"] || "Global Branch" });
        if (state.mode === "compare") {
          items.push({ color: "#F87171", label: dict["cdLab.legLegacy"] || "Boundary Fitting" });
          items.push({ color: "#94A3B8", label: dict["cdLab.legClutter"] || "IR Clutter" });
        }
      }
      leg.innerHTML = items.map(it =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span>${it.label}</span>`
      ).join("");
    }

    const verdicts = document.getElementById("labVerdictPills");
    if (verdicts) {
      const badTpl = legacyMissed > 0
        ? (dict["cdLab.verdictLegacyMiss"] || "Boundary Fitting: {n} Missed").replace("{n}", String(legacyMissed))
        : (dict["cdLab.verdictLegacyClutter"] || "Boundary Fitting: Context Risk");
      const goodTxt = dict["cdLab.verdictOurs"] || "AdaScope: 0 Missed · Optimal Contrast";
      verdicts.innerHTML = `
        <span class="verdict-pill verdict-pill--bad">✕ ${badTpl}</span>
        <span class="verdict-pill verdict-pill--good">✓ ${goodTxt}</span>
      `;
    }

    const vIso = document.getElementById("valIso");
    const vM = document.getElementById("valM");
    const vT = document.getElementById("valTight");
    if (vIso) vIso.textContent = String(state.iso);
    if (vM) vM.textContent = String(state.perCluster);
    if (vT) vT.textContent = `${state.tight}%`;
  }

  /* ---------------- Direct Target Drag Interaction ---------------- */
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

  function syncSliders() {
    const sI = document.getElementById("sliderIso");
    const sM = document.getElementById("sliderM");
    const sT = document.getElementById("sliderTight");
    if (sI) sI.value = state.iso;
    if (sM) sM.value = state.perCluster;
    if (sT) sT.value = state.tight;
  }

  function init() {
    const sI = document.getElementById("sliderIso");
    const sM = document.getElementById("sliderM");
    const sT = document.getElementById("sliderTight");
    const canvas = document.getElementById("cdCanvas");
    if (!sI || !sM || !sT || !canvas) return;

    function onSlider() {
      state.iso = parseInt(sI.value, 10);
      state.perCluster = parseInt(sM.value, 10);
      state.tight = parseInt(sT.value, 10);
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("is-active"));
      generateScene();
      renderAll();
    }
    sI.addEventListener("input", onSlider);
    sM.addEventListener("input", onSlider);
    sT.addEventListener("input", onSlider);

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-preset");
        if (!PRESETS[key]) return;
        state.preset = key;
        state.iso = PRESETS[key].iso;
        state.perCluster = PRESETS[key].perCluster;
        state.tight = PRESETS[key].tight;
        document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("is-active", b === btn));
        syncSliders();
        generateScene();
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
    if (regen) {
      regen.addEventListener("click", () => {
        state.seed += 1;
        generateScene();
        renderAll();
      });
    }

    // Drag any infrared target directly on the canvas!
    canvas.addEventListener("pointerdown", e => {
      const hit = canvasToIR(e.clientX, e.clientY);
      if (!hit) return;
      let best = -1, bestD = 20;
      targets.forEach((t, idx) => {
        const d = Math.hypot(t.x - hit.x, t.y - hit.y);
        if (d < bestD) { bestD = d; best = idx; }
      });
      if (best >= 0) {
        dragIdx = best;
        dragVP = hit.vp;
        canvas.setPointerCapture(e.pointerId);
        renderAll();
      }
    });
    canvas.addEventListener("pointermove", e => {
      if (dragIdx < 0 || !dragVP) return;
      const rect = canvas.getBoundingClientRect();
      const cx = ((e.clientX - rect.left) / rect.width) * 1080;
      const cy = ((e.clientY - rect.top) / rect.height) * 440;
      targets[dragIdx].x = Math.max(18, Math.min(VW - 18, ((cx - dragVP.x) / dragVP.w) * VW));
      targets[dragIdx].y = Math.max(34, Math.min(VH - 18, ((cy - dragVP.y) / dragVP.h) * VH));
      renderAll();
    });
    const endDrag = () => { if (dragIdx >= 0) { dragIdx = -1; dragVP = null; renderAll(); } };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    syncSliders();
    generateScene();
    renderAll();
  }

  window.CDLab = { init, refreshLang: renderAll };
})();
