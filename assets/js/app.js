/* AdaScope — Main Interactive Controller (i18n, Tables, SVG Charts, Slider, Lightbox) */
(function () {
  const S = {
    lang: "en",
    paradigm: "ALL",
    sortKey: null,
    sortDir: "desc",
    cdMetric: "map",
    galleryId: "quality",
    sliderPct: 50
  };

  function t(key) {
    const dict = (window.I18N && window.I18N[S.lang]) || {};
    return dict[key] !== undefined ? dict[key] : ((window.I18N && window.I18N.en && window.I18N.en[key]) || key);
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => { el.hidden = true; }, 2800);
  }

  function renderMath() {
    if (!window.katex) return;
    document.querySelectorAll("[data-math]").forEach(el => {
      try {
        window.katex.render(el.getAttribute("data-math"), el, { displayMode: true, throwOnError: false });
      } catch (_) {}
    });
  }

  function renderAuthors() {
    const box = document.getElementById("authorsBlock");
    if (!box || !window.SITE_CONFIG) return;
    const cfg = window.SITE_CONFIG;
    const authorsHtml = cfg.authors.map(a => {
      const sup = a.affs.join(",") + (a.corresponding ? ",†" : "");
      const inner = a.url
        ? `<a href="${a.url}" ${a.url.startsWith("http") ? 'target="_blank" rel="noopener noreferrer"' : ""}>${a.name}</a>`
        : `<span>${a.name}</span>`;
      return `<span class="author-item">${inner}<sup>${sup}</sup></span>`;
    }).join("");

    const affsHtml = cfg.affiliations.map(af =>
      `<span class="affiliation-item"><sup>${af.id}</sup>${S.lang === "zh" ? af.zh : af.en}</span>`
    ).join("");

    box.innerHTML = `
      <div class="author-list">${authorsHtml}</div>
      <div class="affiliation-list">${affsHtml}</div>
      <div class="author-notes">
        <span>${t("hero.corrNote")} (<a href="mailto:${cfg.correspondingEmail}">${cfg.correspondingEmail}</a>)</span>
        <span>${t("hero.orgNote")} <a href="${cfg.orgUrl}" target="_blank" rel="noopener noreferrer">GrokCV</a></span>
      </div>
    `;
  }

  function applyI18n() {
    document.documentElement.setAttribute("lang", S.lang === "zh" ? "zh-CN" : "en");
    document.documentElement.setAttribute("data-lang", S.lang);

    document.querySelectorAll("[data-i18n]").forEach(el => {
      const val = t(el.getAttribute("data-i18n"));
      if (val !== undefined) el.textContent = val;
    });
    document.querySelectorAll("[data-i18n-html]").forEach(el => {
      const val = t(el.getAttribute("data-i18n-html"));
      if (val !== undefined) el.innerHTML = val;
    });

    document.querySelectorAll("[data-lang-btn]").forEach(btn => {
      const active = btn.getAttribute("data-lang-btn") === S.lang;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    renderAuthors();
    renderDenseTable();
    renderCDChart();
    renderCDTable();
    renderSparseTable();
    renderAblationTables();
    renderExpansionChart();
    renderGallery();
    if (window.CDLab) window.CDLab.refreshLang();
  }

  /* ---------------- DenseSIRST SOTA Sortable/Filterable Table ---------------- */
  function renderDenseTable() {
    const tbl = document.getElementById("tableDenseSIRST");
    if (!tbl || !window.ADASCOPE_DATA) return;
    let rows = window.ADASCOPE_DATA.denseSIRST.filter(r => S.paradigm === "ALL" || r.paradigm === S.paradigm);

    if (S.sortKey) {
      rows = [...rows].sort((a, b) => {
        const d = a[S.sortKey] - b[S.sortKey];
        return S.sortDir === "asc" ? d : -d;
      });
    }

    const best = {
      map: Math.max(...rows.map(r => r.map)),
      recall: Math.max(...rows.map(r => r.recall)),
      pr: Math.max(...rows.map(r => r.pr)),
      f1: Math.max(...rows.map(r => r.f1)),
      f2: Math.max(...rows.map(r => r.f2))
    };

    const cols = [
      { key: "method",   label: S.lang === "zh" ? "方法" : "Method", align: "col-left" },
      { key: "paradigm", label: S.lang === "zh" ? "范式" : "Paradigm", align: "col-left" },
      { key: "backbone", label: S.lang === "zh" ? "主干" : "Backbone", align: "col-left" },
      { key: "flops",    label: "FLOPs(G) ↓", sortable: true },
      { key: "params",   label: "Params(M) ↓", sortable: true },
      { key: "map",      label: "mAP₅₀ ↑", sortable: true },
      { key: "recall",   label: "Recall₅₀ ↑", sortable: true },
      { key: "pr",       label: "PR ↑", sortable: true },
      { key: "f1",       label: "F1 ↑", sortable: true },
      { key: "f2",       label: "F2 ↑", sortable: true }
    ];

    const thead = `<thead><tr>${cols.map(c => {
      const sorted = S.sortKey === c.key;
      const ind = c.sortable ? `<span class="sort-ind">${sorted ? (S.sortDir === "asc" ? "▲" : "▼") : "⇅"}</span>` : "";
      return `<th class="${c.align || ""} ${c.sortable ? "is-sortable" : ""} ${sorted ? "is-sorted" : ""}" ${c.sortable ? `data-sort="${c.key}"` : ""}>${c.label}${ind}</th>`;
    }).join("")}</tr></thead>`;

    const fmt = (v, n = 3) => (v === 0.602 || v === 0.732 ? v.toFixed(3) : Number(v).toFixed(n));
    const tbody = `<tbody>${rows.map(r => `
      <tr class="${r.ours ? "row-ours" : ""}">
        <td class="col-left">${r.method}</td>
        <td class="col-left"><span class="paradigm-badge">${r.paradigm}</span></td>
        <td class="col-left">${r.backbone}</td>
        <td>${r.flops.toFixed(2)}</td>
        <td>${r.params.toFixed(2)}</td>
        <td class="${r.map === best.map ? "cell-best" : ""}">${fmt(r.map, r.map < 0.02 || r.map === 0.4117 || r.map === 0.3086 || r.map === 0.2666 ? 4 : 3)}</td>
        <td class="${r.recall === best.recall ? "cell-best" : ""}">${fmt(r.recall, r.recall === 0.1349 || r.recall === 0.4351 || r.recall === 0.5096 || r.recall === 0.5706 ? 4 : 3)}</td>
        <td class="${r.pr === best.pr ? "cell-best" : ""}">${fmt(r.pr, 4)}</td>
        <td class="${r.f1 === best.f1 ? "cell-best" : ""}">${fmt(r.f1, 4)}</td>
        <td class="${r.f2 === best.f2 ? "cell-best" : ""}">${fmt(r.f2, 4)}</td>
      </tr>
    `).join("")}</tbody>`;

    tbl.innerHTML = thead + tbody;
    tbl.querySelectorAll("th[data-sort]").forEach(th => {
      th.addEventListener("click", () => {
        const k = th.getAttribute("data-sort");
        if (S.sortKey === k) {
          S.sortDir = S.sortDir === "desc" ? "asc" : "desc";
        } else {
          S.sortKey = k;
          S.sortDir = (k === "flops" || k === "params") ? "asc" : "desc";
        }
        renderDenseTable();
      });
    });
  }

  /* ---------------- CD Stratification Interactive SVG Chart & Table ---------------- */
  function renderCDChart() {
    const wrap = document.getElementById("cdRegimeChart");
    const leg = document.getElementById("cdChartLegend");
    if (!wrap || !window.ADASCOPE_DATA) return;

    const series = window.ADASCOPE_DATA.cdStrata.filter(d => d.chart);
    const isMap = S.cdMetric === "map";
    const W = 820, H = 310, padL = 62, padR = 128, padT = 26, padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const yMax = isMap ? 0.85 : 1.00;
    const xLabels = S.lang === "zh"
      ? ["低聚集度 (Low < 0.50)", "中聚集度 (Mid [0.50, 1.00))", "高聚集度 (High ≥ 1.00)"]
      : ["Low-CD (< 0.50)", "Mid-CD [0.50, 1.00)", "High-CD (≥ 1.00)"];
    const xs = [padL + plotW * 0.08, padL + plotW * 0.50, padL + plotW * 0.92];
    const yPos = v => padT + plotH * (1 - v / yMax);

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cluster Degree performance chart">`;
    // Horizontal gridlines
    const ticks = isMap ? [0, 0.2, 0.4, 0.6, 0.8] : [0, 0.2, 0.4, 0.6, 0.8, 1.0];
    ticks.forEach(tk => {
      const y = yPos(tk);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(20,24,36,0.08)" stroke-dasharray="${tk === 0 ? "" : "4 4"}"/>`;
      svg += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" fill="#64748B">${tk.toFixed(1)}</text>`;
    });

    // Vertical regime guide bands
    xs.forEach((x, i) => {
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="rgba(20,24,36,0.06)"/>`;
      svg += `<text x="${x}" y="${H - 16}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">${xLabels[i]}</text>`;
    });

    // Highlight AdaScope gap on High-CD
    const ours = series.find(d => d.ours);
    const valsOurs = isMap ? [ours.lowM, ours.midM, ours.highM] : [ours.lowR, ours.midR, ours.highR];
    const runnerHigh = isMap ? 0.4764 : 0.615;
    svg += `<line x1="${xs[2]}" y1="${yPos(valsOurs[2])}" x2="${xs[2]}" y2="${yPos(runnerHigh)}" stroke="rgba(217,78,31,0.35)" stroke-width="2" stroke-dasharray="3 3"/>`;
    svg += `<rect x="${xs[2] + 8}" y="${(yPos(valsOurs[2]) + yPos(runnerHigh)) / 2 - 11}" width="110" height="22" rx="11" fill="rgba(217,78,31,0.12)" stroke="rgba(217,78,31,0.35)"/>`;
    svg += `<text x="${xs[2] + 63}" y="${(yPos(valsOurs[2]) + yPos(runnerHigh)) / 2 + 4}" text-anchor="middle" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace" fill="#D94E1F">+${((valsOurs[2] - runnerHigh) * 100).toFixed(1)} pts</text>`;

    // Series lines (draw AdaScope last on top)
    series.forEach(d => {
      const vals = isMap ? [d.lowM, d.midM, d.highM] : [d.lowR, d.midR, d.highR];
      const pts = vals.map((v, i) => `${xs[i]},${yPos(v)}`).join(" ");
      svg += `<polyline fill="none" stroke="${d.color}" stroke-width="${d.ours ? 3.4 : 2}" stroke-opacity="${d.ours ? 1 : 0.78}" points="${pts}"/>`;
      vals.forEach((v, i) => {
        const r = d.ours ? 5.5 : 3.8;
        svg += `<circle cx="${xs[i]}" cy="${yPos(v)}" r="${r}" fill="${d.ours ? d.color : "#FFFFFF"}" stroke="${d.color}" stroke-width="2.2"><title>${d.method}: ${v.toFixed(4)}</title></circle>`;
        if (d.ours) {
          svg += `<text x="${xs[i]}" y="${yPos(v) - 11}" text-anchor="middle" font-size="11.5" font-weight="700" font-family="JetBrains Mono, monospace" fill="#D94E1F">${v.toFixed(4)}</text>`;
        }
      });
      // Right-hand endpoint label for non-overlapping key methods
      if (d.ours || d.method === "BAFE-Net" || d.method === "HFMNet" || d.method === "SSCFNet") {
        const yOff = d.method === "HFMNet" && isMap ? 12 : (d.method === "SSCFNet" && isMap ? 5 : 4);
        svg += `<text x="${xs[2] + 10}" y="${yPos(vals[2]) + yOff}" font-size="11" font-weight="${d.ours ? 700 : 600}" fill="${d.color}">${d.ours ? "AdaScope" : d.method}</text>`;
      }
    });

    svg += `</svg>`;
    wrap.innerHTML = svg;

    if (leg) {
      leg.innerHTML = series.map(d =>
        `<span class="chart-legend-item"><span class="chart-legend-line" style="background:${d.color};height:${d.ours ? 4 : 2.5}px"></span>${d.method}</span>`
      ).join("");
    }
  }

  function renderCDTable() {
    const tbl = document.getElementById("tableCDStrata");
    if (!tbl || !window.ADASCOPE_DATA) return;
    const rows = window.ADASCOPE_DATA.cdStrata;
    const zh = S.lang === "zh";
    tbl.innerHTML = `
      <thead>
        <tr>
          <th class="col-left" rowspan="2">${zh ? "方法" : "Method"}</th>
          <th class="col-center" colspan="2">${zh ? "整体 (Overall)" : "Overall"}</th>
          <th class="col-center" colspan="2">${zh ? "低 CD (<0.50)" : "Low (<0.50)"}</th>
          <th class="col-center" colspan="2">${zh ? "中 CD [0.50,1.00)" : "Mid [0.50,1.00)"}</th>
          <th class="col-center" colspan="2">${zh ? "高 CD (≥1.00)" : "High (≥1.00)"}</th>
        </tr>
        <tr><th>mAP</th><th>Recall</th><th>mAP</th><th>Recall</th><th>mAP</th><th>Recall</th><th>mAP</th><th>Recall</th></tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td class="col-left">${r.method}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.overallM.toFixed(r.ours ? 3 : 4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.overallR.toFixed(r.ours ? 3 : 4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.lowM.toFixed(4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.lowR.toFixed(4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.midM.toFixed(4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.midR.toFixed(4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.highM.toFixed(4)}</td>
            <td class="${r.ours ? "cell-best" : ""}">${r.highR.toFixed(4)}</td>
          </tr>
        `).join("")}
      </tbody>
    `;
  }

  /* ---------------- Sparse Benchmarks Table ---------------- */
  function renderSparseTable() {
    const tbl = document.getElementById("tableSparse");
    if (!tbl || !window.ADASCOPE_DATA) return;
    const rows = window.ADASCOPE_DATA.sparseBench;
    const best = {
      sM: Math.max(...rows.map(r => r.sirstM)),
      sR: Math.max(...rows.map(r => r.sirstR)),
      iM: Math.max(...rows.map(r => r.irstdM)),
      iR: Math.max(...rows.map(r => r.irstdR))
    };
    const zh = S.lang === "zh";
    tbl.innerHTML = `
      <thead>
        <tr>
          <th class="col-left" rowspan="2">${zh ? "方法" : "Method"}</th>
          <th class="col-center" colspan="2">SIRST</th>
          <th class="col-center" colspan="2">IRSTD-1K</th>
          <th rowspan="2">Params(M)</th>
          <th rowspan="2">FLOPs(G)</th>
          <th rowspan="2">FPS</th>
        </tr>
        <tr><th>mAP₅₀ (%)</th><th>Recall₅₀ (%)</th><th>mAP₅₀ (%)</th><th>Recall₅₀ (%)</th></tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td class="col-left">${r.method}</td>
            <td class="${r.sirstM === best.sM ? "cell-best" : ""}">${r.sirstM.toFixed(2)}</td>
            <td class="${r.sirstR === best.sR ? "cell-best" : ""}">${r.sirstR.toFixed(2)}</td>
            <td class="${r.irstdM === best.iM ? "cell-best" : ""}">${r.irstdM.toFixed(2)}</td>
            <td class="${r.irstdR === best.iR ? "cell-best" : ""}">${r.irstdR.toFixed(2)}</td>
            <td>${r.params.toFixed(2)}</td>
            <td>${r.flops.toFixed(2)}</td>
            <td>${r.fps.toFixed(2)}</td>
          </tr>
        `).join("")}
      </tbody>
    `;
  }

  /* ---------------- Ablation Tables & Fixed-vs-Adaptive SVG Chart ---------------- */
  function renderAblationTables() {
    const zh = S.lang === "zh";
    const tComp = document.getElementById("tableAblComponent");
    if (tComp) {
      const fmtDelta = d => !d ? "" : `<span class="${d.startsWith("+") ? "delta-gain" : "delta-drop"}">${d}</span>`;
      tComp.innerHTML = `
        <thead><tr><th class="col-left">#</th><th class="col-left">${zh ? "粗定位 / 配置" : "Coarse Stage"}</th><th>mAP₅₀</th><th>Recall₅₀</th></tr></thead>
        <tbody>
          ${window.ADASCOPE_DATA.ablComponent.map(r => {
            if (r.group) return `<tr class="row-group"><td colspan="4">${zh ? r.group.zh : r.group.en}</td></tr>`;
            return `<tr class="${r.ours ? "row-ours" : ""}">
              <td class="col-left">${r.id}</td>
              <td class="col-left">${r.name}</td>
              <td class="${r.ours || r.bestSub ? "cell-best" : ""}">${r.map.toFixed(3)}${fmtDelta(r.dMap)}</td>
              <td class="${r.ours || r.bestSub ? "cell-best" : ""}">${r.recall.toFixed(3)}${fmtDelta(r.dRec)}</td>
            </tr>`;
          }).join("")}
        </tbody>
      `;
    }

    const tRL = document.getElementById("tableAblRL");
    if (tRL) {
      tRL.innerHTML = `
        <thead><tr><th class="col-left">#</th><th class="col-left">${zh ? "策略算法" : "Algorithm"}</th><th>mAP₅₀</th><th>Recall₅₀</th></tr></thead>
        <tbody>
          ${window.ADASCOPE_DATA.ablRL.map(r => `
            <tr class="${r.ours ? "row-ours" : ""}">
              <td class="col-left">${r.id}</td>
              <td class="col-left">${r.algo}</td>
              <td class="${r.ours ? "cell-best" : ""}">${r.map.toFixed(3)}</td>
              <td class="${r.bestRecall ? "cell-best" : ""}">${r.recall.toFixed(3)}</td>
            </tr>
          `).join("")}
        </tbody>
      `;
    }

    const tStride = document.getElementById("tableAblStride");
    if (tStride) {
      tStride.innerHTML = `
        <thead><tr><th class="col-left">#</th><th class="col-left">${zh ? "特征层 / 步长" : "Feature / Stride"}</th><th>mAP₅₀</th><th>Recall₅₀</th></tr></thead>
        <tbody>
          ${window.ADASCOPE_DATA.ablStride.map(r => `
            <tr class="${r.ours ? "row-ours" : ""}">
              <td class="col-left">${r.id}</td>
              <td class="col-left">${r.cfg}</td>
              <td class="${r.ours ? "cell-best" : ""}">${r.map.toFixed(3)}</td>
              <td class="${r.ours ? "cell-best" : ""}">${r.recall.toFixed(3)}</td>
            </tr>
          `).join("")}
        </tbody>
      `;
    }
  }

  function renderExpansionChart() {
    const wrap = document.getElementById("expansionChart");
    if (!wrap || !window.ADASCOPE_DATA) return;
    const rows = window.ADASCOPE_DATA.ablExpansion;
    const fixed = rows.filter(r => !r.ours);
    const arfr = rows.find(r => r.ours);

    const W = 520, H = 290, padL = 48, padR = 24, padT = 30, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yMin = 0.40, yMax = 0.78;
    const yPos = v => padT + plotH * (1 - (v - yMin) / (yMax - yMin));
    const xPos = i => padL + (i / (rows.length - 1)) * plotW;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Fixed expansion vs adaptive ARFR chart">`;
    [0.45, 0.55, 0.65, 0.75].forEach(tk => {
      const y = yPos(tk);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(20,24,36,0.08)" stroke-dasharray="4 4"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" font-family="JetBrains Mono, monospace" fill="#64748B">${tk.toFixed(2)}</text>`;
    });

    // ARFR reference dashed lines
    svg += `<line x1="${padL}" y1="${yPos(arfr.map)}" x2="${W - padR}" y2="${yPos(arfr.map)}" stroke="rgba(217,78,31,0.35)" stroke-dasharray="5 4" stroke-width="1.5"/>`;
    svg += `<line x1="${padL}" y1="${yPos(arfr.recall)}" x2="${W - padR}" y2="${yPos(arfr.recall)}" stroke="rgba(29,78,216,0.30)" stroke-dasharray="5 4" stroke-width="1.5"/>`;

    // Curves across fixed expansion ratios
    const mapPts = fixed.map((r, i) => `${xPos(i)},${yPos(r.map)}`).join(" ");
    const recPts = fixed.map((r, i) => `${xPos(i)},${yPos(r.recall)}`).join(" ");
    svg += `<polyline fill="none" stroke="#1D4ED8" stroke-width="2.2" points="${recPts}"/>`;
    svg += `<polyline fill="none" stroke="#D94E1F" stroke-width="2.6" points="${mapPts}"/>`;

    // Bars/markers for ARFR on last slot
    const ax = xPos(rows.length - 1);
    svg += `<rect x="${ax - 22}" y="${padT}" width="44" height="${plotH}" rx="8" fill="rgba(217,78,31,0.08)"/>`;

    rows.forEach((r, i) => {
      const cx = xPos(i);
      svg += `<text x="${cx}" y="${H - 16}" text-anchor="middle" font-size="10.5" font-weight="${r.ours ? 700 : 500}" font-family="JetBrains Mono, monospace" fill="${r.ours ? "#D94E1F" : "#475569"}">${r.label}</text>`;
      svg += `<circle cx="${cx}" cy="${yPos(r.recall)}" r="${r.ours ? 5.2 : 3.5}" fill="${r.ours ? "#1D4ED8" : "#FFFFFF"}" stroke="#1D4ED8" stroke-width="2"><title>${r.label} Recall50: ${r.recall.toFixed(3)}</title></circle>`;
      svg += `<circle cx="${cx}" cy="${yPos(r.map)}" r="${r.ours ? 5.5 : 3.8}" fill="${r.ours ? "#D94E1F" : "#FFFFFF"}" stroke="#D94E1F" stroke-width="2.2"><title>${r.label} mAP50: ${r.map.toFixed(3)}</title></circle>`;
      if (r.ours || r.label === "3.0×" || r.label === "4.0×") {
        svg += `<text x="${cx}" y="${yPos(r.map) - 9}" text-anchor="middle" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace" fill="#D94E1F">${r.map.toFixed(3)}</text>`;
      }
      if (r.ours) {
        svg += `<text x="${cx}" y="${yPos(r.recall) - 9}" text-anchor="middle" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace" fill="#1D4ED8">${r.recall.toFixed(3)}</text>`;
      }
    });

    // Mini legend inside top-left
    svg += `<circle cx="${padL + 8}" cy="14" r="4" fill="#D94E1F"/><text x="${padL + 16}" y="18" font-size="10.5" font-weight="600" fill="#334155">mAP₅₀</text>`;
    svg += `<circle cx="${padL + 78}" cy="14" r="4" fill="#1D4ED8"/><text x="${padL + 86}" y="18" font-size="10.5" font-weight="600" fill="#334155">Recall₅₀</text>`;
    svg += `</svg>`;
    wrap.innerHTML = svg;
  }

  /* ---------------- Interactive C2 vs C5 Curtain Slider ---------------- */
  function initCompareSlider() {
    const stage = document.getElementById("compareStage");
    const overlay = document.getElementById("compareOverlay");
    const divider = document.getElementById("compareDivider");
    if (!stage || !overlay || !divider) return;

    function setPos(pct) {
      S.sliderPct = Math.max(0, Math.min(100, pct));
      overlay.style.clipPath = `inset(0 ${(100 - S.sliderPct).toFixed(2)}% 0 0)`;
      divider.style.left = `${S.sliderPct.toFixed(2)}%`;
      stage.setAttribute("aria-valuenow", String(Math.round(S.sliderPct)));
      document.querySelectorAll(".quick-snap-btn").forEach(b => {
        b.classList.toggle("is-active", Math.abs(Number(b.getAttribute("data-snap")) - S.sliderPct) < 2);
      });
    }

    function updateFromClientX(clientX) {
      const rect = stage.getBoundingClientRect();
      setPos(((clientX - rect.left) / rect.width) * 100);
    }

    let dragging = false;
    stage.addEventListener("pointerdown", e => {
      dragging = true;
      stage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointermove", e => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointerup", () => { dragging = false; });
    stage.addEventListener("pointercancel", () => { dragging = false; });

    stage.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft") { e.preventDefault(); setPos(S.sliderPct - 5); }
      else if (e.key === "ArrowRight") { e.preventDefault(); setPos(S.sliderPct + 5); }
      else if (e.key === "Home") { e.preventDefault(); setPos(0); }
      else if (e.key === "End") { e.preventDefault(); setPos(100); }
    });

    document.querySelectorAll(".quick-snap-btn").forEach(btn => {
      btn.addEventListener("click", () => setPos(Number(btn.getAttribute("data-snap"))));
    });
  }

  /* ---------------- Tabbed Qualitative Gallery & Lightbox ---------------- */
  function renderGallery() {
    const tabsEl = document.getElementById("galleryTabs");
    const viewEl = document.getElementById("galleryViewer");
    if (!tabsEl || !viewEl || !window.ADASCOPE_DATA) return;
    const zh = S.lang === "zh";
    const items = window.ADASCOPE_DATA.gallery;
    const active = items.find(x => x.id === S.galleryId) || items[0];

    tabsEl.innerHTML = items.map(it =>
      `<button type="button" class="gallery-tab-btn ${it.id === active.id ? "is-active" : ""}" data-gal-id="${it.id}" role="tab" aria-selected="${it.id === active.id}">${zh ? it.tabZh : it.tabEn}</button>`
    ).join("");

    tabsEl.querySelectorAll("[data-gal-id]").forEach(btn => {
      btn.addEventListener("click", () => {
        S.galleryId = btn.getAttribute("data-gal-id");
        renderGallery();
      });
    });

    const title = zh ? active.titleZh : active.titleEn;
    const cap = zh ? active.capZh : active.capEn;
    viewEl.innerHTML = `
      <figure class="figure-frame" id="activeGalleryFigure">
        <div class="figure-toolbar">
          <span class="figure-badge">${title}</span>
          <button type="button" class="zoom-hint" aria-label="Zoom image">
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
            <span>${t("ui.clickZoom")}</span>
          </button>
        </div>
        <img class="gallery-figure-img" src="${active.src}" alt="${title}" width="${active.w}" height="${active.h}" loading="lazy" />
        <figcaption>${cap}</figcaption>
      </figure>
    `;
    const fig = document.getElementById("activeGalleryFigure");
    if (fig) fig.addEventListener("click", () => openLightbox(active.src, title, cap));
  }

  function openLightbox(src, title, caption) {
    const lb = document.getElementById("lightbox");
    const img = document.getElementById("lbImg");
    const ttl = document.getElementById("lbTitle");
    const cap = document.getElementById("lbCaption");
    const body = document.getElementById("lbBody");
    const zBtn = document.getElementById("lbZoomBtn");
    if (!lb || !img) return;
    img.src = src;
    img.alt = title;
    if (ttl) ttl.textContent = title;
    if (cap) cap.innerHTML = caption || "";
    if (body) body.classList.remove("is-zoomed");
    if (zBtn) zBtn.textContent = t("ui.toggleZoom");
    lb.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    const lb = document.getElementById("lightbox");
    if (!lb) return;
    lb.hidden = true;
    document.body.style.overflow = "";
  }

  function initLightbox() {
    document.querySelectorAll(".figure-frame[data-lightbox-src]").forEach(fig => {
      fig.addEventListener("click", () => {
        const src = fig.getAttribute("data-lightbox-src");
        const tk = fig.getAttribute("data-lightbox-title-key");
        const ck = fig.getAttribute("data-lightbox-cap-key");
        openLightbox(src, tk ? t(tk) : "Figure", ck ? t(ck) : "");
      });
    });

    document.querySelectorAll("[data-lb-close]").forEach(el => el.addEventListener("click", closeLightbox));
    const zBtn = document.getElementById("lbZoomBtn");
    const body = document.getElementById("lbBody");
    const img = document.getElementById("lbImg");
    function toggleZoom() {
      if (!body) return;
      const zoomed = body.classList.toggle("is-zoomed");
      if (zBtn) zBtn.textContent = zoomed ? t("ui.resetZoom") : t("ui.toggleZoom");
    }
    if (zBtn) zBtn.addEventListener("click", toggleZoom);
    if (img) img.addEventListener("click", toggleZoom);
    document.addEventListener("keydown", e => { if (e.key === "Escape") closeLightbox(); });
  }

  /* ---------------- Tabs, Copy, Scroll-Spy & Bootstrap ---------------- */
  function initControls() {
    // Language switch
    const urlLang = new URLSearchParams(window.location.search).get("lang");
    const saved = localStorage.getItem("adascope_lang");
    S.lang = (urlLang === "zh" || urlLang === "en") ? urlLang : ((saved === "zh" || saved === "en") ? saved : "en");

    document.querySelectorAll("[data-lang-btn]").forEach(btn => {
      btn.addEventListener("click", () => {
        S.lang = btn.getAttribute("data-lang-btn");
        localStorage.setItem("adascope_lang", S.lang);
        applyI18n();
      });
    });

    // arXiv button
    const arxivBtn = document.getElementById("arxivBtn");
    if (arxivBtn) {
      if (window.SITE_CONFIG && window.SITE_CONFIG.arxivUrl) {
        arxivBtn.classList.remove("btn-disabled-soft");
        arxivBtn.addEventListener("click", () => window.open(window.SITE_CONFIG.arxivUrl, "_blank", "noopener,noreferrer"));
      } else {
        arxivBtn.addEventListener("click", () => showToast(t("ui.arxivToast")));
      }
    }

    // Benchmark tabs
    document.querySelectorAll("[data-bench-tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-bench-tab");
        document.querySelectorAll("[data-bench-tab]").forEach(b => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".bench-panel").forEach(p => {
          const match = p.id === `panel-${id}`;
          p.hidden = !match;
          p.classList.toggle("is-active", match);
        });
      });
    });

    // DenseSIRST paradigm filters
    document.querySelectorAll("#paradigmFilters [data-paradigm]").forEach(btn => {
      btn.addEventListener("click", () => {
        S.paradigm = btn.getAttribute("data-paradigm");
        document.querySelectorAll("#paradigmFilters [data-paradigm]").forEach(b => b.classList.toggle("is-active", b === btn));
        renderDenseTable();
      });
    });

    // CD Chart metric toggle
    document.querySelectorAll("[data-cd-metric]").forEach(btn => {
      btn.addEventListener("click", () => {
        S.cdMetric = btn.getAttribute("data-cd-metric");
        document.querySelectorAll("[data-cd-metric]").forEach(b => b.classList.toggle("is-active", b === btn));
        renderCDChart();
      });
    });

    // Copy BibTeX
    const copyBtn = document.getElementById("copyBibBtn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const code = (document.getElementById("bibtexCode") || {}).textContent || "";
        try {
          if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(code);
          } else {
            const ta = document.createElement("textarea");
            ta.value = code;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
          }
          showToast(t("ui.copiedToast"));
        } catch (_) {
          showToast("Copy failed — please select text manually.");
        }
      });
    }

    // Mobile menu
    const mBtn = document.getElementById("mobileMenuBtn");
    const mDrawer = document.getElementById("mobileDrawer");
    if (mBtn && mDrawer) {
      mBtn.addEventListener("click", () => {
        const open = mDrawer.hidden;
        mDrawer.hidden = !open;
        mBtn.setAttribute("aria-expanded", String(open));
      });
      mDrawer.querySelectorAll("a").forEach(a => a.addEventListener("click", () => {
        mDrawer.hidden = true;
        mBtn.setAttribute("aria-expanded", "false");
      }));
    }

    // Scroll-spy for top navigation
    const sections = ["overview", "cd-lab", "method", "benchmarks", "visuals", "citation"]
      .map(id => document.getElementById(id)).filter(Boolean);
    const navLinks = document.querySelectorAll(".nav-link[data-nav]");
    if ("IntersectionObserver" in window && sections.length) {
      const io = new IntersectionObserver(entries => {
        entries.forEach(ent => {
          if (ent.isIntersecting) {
            navLinks.forEach(l => l.classList.toggle("is-active", l.getAttribute("data-nav") === ent.target.id));
          }
        });
      }, { rootMargin: "-28% 0px -60% 0px" });
      sections.forEach(sec => io.observe(sec));
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    initCompareSlider();
    initLightbox();
    if (window.CDLab) window.CDLab.init();
    applyI18n();
    // KaTeX script has `defer`, trigger on load as well
    renderMath();
    window.addEventListener("load", renderMath);
  });
})();
