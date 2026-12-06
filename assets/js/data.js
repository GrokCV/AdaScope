/* AdaScope — Verified Configuration & Experimental Data (Unified 0.602 TOOD) */
window.SITE_CONFIG = {
  arxivUrl: null, // Set to your live arXiv URL anytime (e.g., "https://arxiv.org/abs/2607.xxxxx")
  githubUrl: "https://github.com/GrokCV/AdaScope",
  datasetUrl: "https://github.com/GrokCV/DenseSIRST",
  orgUrl: "https://github.com/GrokCV",
  correspondingEmail: "yimian.dai@gmail.com",
  authors: [
    { name: "Jingtang Chen", affs: [1, 2], corresponding: false, url: null },
    { name: "Zhu Liu",       affs: [3],    corresponding: false, url: null },
    { name: "Mingjian Fu",   affs: [2],    corresponding: false, url: null },
    { name: "Yimian Dai",    affs: [1],    corresponding: true,  url: "mailto:yimian.dai@gmail.com" }
  ],
  affiliations: [
    { id: 1, en: "VCIP, Nankai University",        zh: "南开大学 VCIP 实验室" },
    { id: 2, en: "Fuzhou University",              zh: "福州大学" },
    { id: 3, en: "Dalian University of Technology", zh: "大连理工大学" }
  ]
};

window.ADASCOPE_DATA = {
  denseSIRST: [
    { method: "FCOS",          paradigm: "One-stage",   backbone: "ResNet50", flops: 50.291,  params: 32.113, map: 0.257,  recall: 0.342,  pr: 0.353,  f1: 0.348,  f2: 0.344  },
    { method: "VFNet",         paradigm: "One-stage",   backbone: "ResNet50", flops: 48.317,  params: 32.709, map: 0.253,  recall: 0.336,  pr: 0.348,  f1: 0.342,  f2: 0.338  },
    { method: "YOLOX",         paradigm: "One-stage",   backbone: "--",       flops: 8.578,   params: 8.968,  map: 0.210,  recall: 0.341,  pr: 0.289,  f1: 0.313,  f2: 0.329  },
    { method: "TOOD",          paradigm: "One-stage",   backbone: "ResNet50", flops: 50.456,  params: 32.018, map: 0.256,  recall: 0.355,  pr: 0.352,  f1: 0.353,  f2: 0.354  },
    { method: "DyHead",        paradigm: "One-stage",   backbone: "ResNet50", flops: 27.866,  params: 38.890, map: 0.249,  recall: 0.335,  pr: 0.342,  f1: 0.339,  f2: 0.336  },
    { method: "DDOD",          paradigm: "One-stage",   backbone: "ResNet50", flops: 46.514,  params: 32.378, map: 0.253,  recall: 0.335,  pr: 0.348,  f1: 0.341,  f2: 0.337  },
    { method: "GFL",           paradigm: "One-stage",   backbone: "ResNet50", flops: 52.296,  params: 32.258, map: 0.264,  recall: 0.367,  pr: 0.363,  f1: 0.365,  f2: 0.366  },
    { method: "Cascade R-CNN", paradigm: "Two-stage",   backbone: "ResNet50", flops: 90.978,  params: 69.152, map: 0.136,  recall: 0.188,  pr: 0.622,  f1: 0.289,  f2: 0.218  },
    { method: "SABL",          paradigm: "Two-stage",   backbone: "ResNet50", flops: 125.0,   params: 42.213, map: 0.124,  recall: 0.104,  pr: 0.523,  f1: 0.173,  f2: 0.124  },
    { method: "Dynamic R-CNN", paradigm: "Two-stage",   backbone: "ResNet50", flops: 63.179,  params: 41.348, map: 0.184,  recall: 0.235,  pr: 0.349,  f1: 0.281,  f2: 0.251  },
    { method: "Sparse R-CNN",  paradigm: "End2End",     backbone: "ResNet50", flops: 45.274,  params: 106.0,  map: 0.183,  recall: 0.572,  pr: 0.168,  f1: 0.259,  f2: 0.386  },
    { method: "DAB-DETR",      paradigm: "End2End",     backbone: "ResNet50", flops: 28.939,  params: 43.702, map: 0.005,  recall: 0.054,  pr: 0.055,  f1: 0.054,  f2: 0.054  },
    { method: "DQ-DETR",       paradigm: "End2End",     backbone: "--",       flops: 783.57,  params: 58.68,  map: 0.0149, recall: 0.154,  pr: 0.041,  f1: 0.065,  f2: 0.099  },
    { method: "EFLNet",        paradigm: "End2End",     backbone: "--",       flops: 65.49,   params: 38.335, map: 0.152,  recall: 0.1349, pr: 0.754,  f1: 0.229,  f2: 0.161  },
    { method: "PConv",         paradigm: "End2End",     backbone: "--",       flops: 65.32,   params: 37.136, map: 0.164,  recall: 0.179,  pr: 0.853,  f1: 0.296,  f2: 0.213  },
    { method: "DMNet",         paradigm: "Coarse2Fine", backbone: "ResNet50", flops: 144.45,  params: 63.18,  map: 0.195,  recall: 0.450,  pr: 0.220,  f1: 0.296,  f2: 0.372  },
    { method: "AdaZoom",       paradigm: "Coarse2Fine", backbone: "ResNet50", flops: 49.96,   params: 31.887, map: 0.052,  recall: 0.348,  pr: 0.0360, f1: 0.0554, f2: 0.0819 },
    { method: "YOLC",          paradigm: "Coarse2Fine", backbone: "HRNet",    flops: 121.59,  params: 67.55,  map: 0.335,  recall: 0.477,  pr: 0.3416, f1: 0.3527, f2: 0.3597 },
    { method: "BAFE-Net",      paradigm: "Coarse2Fine", backbone: "ResNet50", flops: 71.639,  params: 35.626, map: 0.283,  recall: 0.335,  pr: 0.4275, f1: 0.3302, f2: 0.2905 },
    { method: "YOLD",          paradigm: "Coarse2Fine", backbone: "HRNet",    flops: 122.62,  params: 67.61,  map: 0.171,  recall: 0.371,  pr: 0.3312, f1: 0.2172, f2: 0.1800 },
    { method: "SSCFNet",       paradigm: "Coarse2Fine", backbone: "--",       flops: 76.29,   params: 19.24,  map: 0.3086, recall: 0.4351, pr: 0.9420, f1: 0.5704, f2: 0.4613 },
    { method: "HFMNet",        paradigm: "Coarse2Fine", backbone: "--",       flops: 11.19,   params: 7.38,   map: 0.4117, recall: 0.5096, pr: 0.7629, f1: 0.6003, f2: 0.5322 },
    { method: "GLSAN",         paradigm: "Coarse2Fine", backbone: "--",       flops: 321.84,  params: 42.66,  map: 0.2666, recall: 0.5706, pr: 0.3830, f1: 0.3868, f2: 0.3890 },
    { method: "AdaScope (Ours)", paradigm: "Coarse2Fine", backbone: "ResNet50", flops: 117.5, params: 39.812, map: 0.602,  recall: 0.732,  pr: 0.6538, f1: 0.6291, f2: 0.6152, ours: true }
  ],
  cdStrata: [
    { method: "BAFE-Net",        overallM: 0.283,  overallR: 0.335,  lowM: 0.1722, lowR: 0.1442, midM: 0.2221, midR: 0.2597, highM: 0.4764, highR: 0.6011, color: "#0D9488", chart: true },
    { method: "FCOS",            overallM: 0.257,  overallR: 0.342,  lowM: 0.1334, lowR: 0.1565, midM: 0.2062, midR: 0.2732, highM: 0.4151, highR: 0.5963, color: "#94A3B8", chart: false },
    { method: "DMNet",           overallM: 0.182,  overallR: 0.1259, lowM: 0.2034, lowR: 0.1948, midM: 0.2326, midR: 0.1239, highM: 0.2357, highR: 0.1361, color: "#94A3B8", chart: false },
    { method: "YOLD",            overallM: 0.171,  overallR: 0.371,  lowM: 0.169,  lowR: 0.302,  midM: 0.175,  midR: 0.390,  highM: 0.190,  highR: 0.421,  color: "#94A3B8", chart: false },
    { method: "AdaZoom",         overallM: 0.052,  overallR: 0.348,  lowM: 0.044,  lowR: 0.330,  midM: 0.060,  midR: 0.344,  highM: 0.048,  highR: 0.366,  color: "#94A3B8", chart: false },
    { method: "YOLC",            overallM: 0.335,  overallR: 0.477,  lowM: 0.248,  lowR: 0.350,  midM: 0.327,  midR: 0.466,  highM: 0.394,  highR: 0.615,  color: "#7C3AED", chart: true },
    { method: "SSCFNet",         overallM: 0.3086, overallR: 0.4351, lowM: 0.2357, lowR: 0.2986, midM: 0.4271, midR: 0.6041, highM: 0.2614, highR: 0.4026, color: "#D97706", chart: true },
    { method: "HFMNet",          overallM: 0.4117, overallR: 0.5096, lowM: 0.3472, lowR: 0.4371, midM: 0.5134, midR: 0.6237, highM: 0.3745, highR: 0.4680, color: "#1D4ED8", chart: true },
    { method: "GLSAN",           overallM: 0.2666, overallR: 0.5706, lowM: 0.2711, lowR: 0.5766, midM: 0.2572, midR: 0.5688, highM: 0.2742, highR: 0.5663, color: "#64748B", chart: true },
    { method: "AdaScope (Ours)", overallM: 0.602,  overallR: 0.732,  lowM: 0.4569, lowR: 0.5971, midM: 0.5460, midR: 0.6989, highM: 0.7834, highR: 0.9214, color: "#D94E1F", chart: true, ours: true }
  ],
  sparseBench: [
    { method: "DNANet",          sirstM: 78.00, sirstR: 86.24, irstdM: 57.35, irstdR: 74.75, params: 4.70,   flops: 57.04,  fps: 8.35   },
    { method: "ResUNet",         sirstM: 67.12, sirstR: 87.16, irstdM: 55.66, irstdR: 76.77, params: 0.90,   flops: 15.32,  fps: 167.94 },
    { method: "ISNet",           sirstM: 0.00,  sirstR: 0.00,  irstdM: 0.67,  irstdR: 8.75,  params: 1.09,   flops: 122.47, fps: 35.28  },
    { method: "UIU-Net",         sirstM: 70.14, sirstR: 87.16, irstdM: 58.40, irstdR: 75.08, params: 50.54,  flops: 217.70, fps: 27.59  },
    { method: "ACM",             sirstM: 0.00,  sirstR: 0.00,  irstdM: 0.00,  irstdR: 0.00,  params: 0.40,   flops: 1.61,   fps: 170.97 },
    { method: "ALCNet",          sirstM: 9.84,  sirstR: 4.59,  irstdM: 0.68,  irstdR: 8.75,  params: 0.52,   flops: 1.51,   fps: 188.51 },
    { method: "SSCFNet",         sirstM: 23.96, sirstR: 80.73, irstdM: 25.35, irstdR: 85.86, params: 19.24,  flops: 76.29,  fps: 13.33  },
    { method: "HFMNet",          sirstM: 39.40, sirstR: 79.91, irstdM: 49.33, irstdR: 86.87, params: 7.38,   flops: 11.19,  fps: 33.25  },
    { method: "AdaScope (Ours)", sirstM: 82.93, sirstR: 81.65, irstdM: 59.04, irstdR: 63.64, params: 39.812, flops: 117.5,  fps: 31.87, ours: true }
  ],
  ablComponent: [
    { id: "1", name: "Global Baseline", map: 0.256, recall: 0.355 },
    { group: { en: "(a) w/o Refiner: coarse-stage alternatives", zh: "(a) 无细化器：粗定位策略对比" } },
    { id: "2", name: "Box Regression", map: 0.370, recall: 0.400 },
    { id: "3", name: "Density Map",    map: 0.350, recall: 0.386 },
    { id: "4", name: "GEDM (Ours)",    map: 0.449, recall: 0.502, bestSub: true },
    { group: { en: "(b) with Supervised Refiner", zh: "(b) 配合几何监督细化器" } },
    { id: "5", name: "GEDM (Ours)",    map: 0.442, dMap: "-0.7", recall: 0.555, dRec: "+5.3" },
    { group: { en: "(c) with ARFR (Ours): RL refiner on coarse inputs", zh: "(c) 配合 ARFR（强化学习自适应细化器）" } },
    { id: "6", name: "Box Regression", map: 0.589, dMap: "+21.9", recall: 0.635, dRec: "+23.5" },
    { id: "7", name: "Density Map",    map: 0.597, dMap: "+24.7", recall: 0.693, dRec: "+30.7" },
    { id: "8", name: "GEDM (Full)",    map: 0.602, dMap: "+15.3", recall: 0.732, dRec: "+23.0", ours: true }
  ],
  ablRL: [
    { id: "(a)", algo: "TRPO", map: 0.578, recall: 0.716 },
    { id: "(b)", algo: "PPO",  map: 0.589, recall: 0.732 },
    { id: "(c)", algo: "SAC",  map: 0.566, recall: 0.735, bestRecall: true },
    { id: "(d)", algo: "GRPO (Default)", map: 0.602, recall: 0.732, ours: true }
  ],
  ablStride: [
    { id: "(a)", cfg: "C3 / stride 8",  map: 0.409, recall: 0.493 },
    { id: "(b)", cfg: "C4 / stride 16", map: 0.541, recall: 0.723 },
    { id: "(c)", cfg: "C5 / stride 32 (Default)", map: 0.602, recall: 0.732, ours: true },
    { id: "(d)", cfg: "C5 / stride 64", map: 0.439, recall: 0.540 }
  ],
  ablExpansion: [
    { label: "1.0×",  map: 0.449, recall: 0.502 },
    { label: "1.25×", map: 0.517, recall: 0.621 },
    { label: "1.5×",  map: 0.524, recall: 0.680 },
    { label: "2.0×",  map: 0.575, recall: 0.636 },
    { label: "2.5×",  map: 0.581, recall: 0.633 },
    { label: "3.0×",  map: 0.581, recall: 0.713 },
    { label: "4.0×",  map: 0.543, recall: 0.641 },
    { label: "ARFR",  map: 0.602, recall: 0.732, ours: true }
  ],
  gallery: [
    {
      id: "quality", src: "./assets/img/quality-test.webp", w: 2400, h: 1170,
      tabEn: "Detection Results", tabZh: "检测结果对比",
      titleEn: "Qualitative Comparison on Loose & Compact Scenes", titleZh: "松散与密集场景下的检测质量对比",
      capEn: "Green circles indicate false alarms; green rectangles mark missed detections. Across both loose clusters with ambiguous margins and compact dense groups, AdaScope substantially reduces false alarms and missed dim targets.",
      capZh: "绿色圆圈表示虚警，绿色矩形表示漏检。无论在边界模糊的松散场景，还是目标耦合严重的紧密聚集场景中，AdaScope 都能显著减少虚警与弱小目标漏检。"
    },
    {
      id: "ablation_vis", src: "./assets/img/ablation-vis.webp", w: 1800, h: 2450,
      tabEn: "Progressive ARFR", tabZh: "ARFR 渐进细化过程",
      titleEn: "Step-by-Step Progressive Scope Refinement in ARFR", titleZh: "ARFR 三阶段渐进式观察范围优化可视化",
      capEn: "Columns show the evolution from the raw GEDM grid cell → center offset correction (a₁) → shape deformation (a₂) → receptive field expansion (a₃) → original image → ground truth mask.",
      capZh: "各列依次展示了从原始 GEDM 网格 → 中心偏移校正（a₁）→ 形状调整（a₂）→ 感受野扩张（a₃）→ 原始图像 → 真值掩码的演化过程，直观呈现静态网格如何演变为分布自适应窗口。"
    },
    {
      id: "backbone", src: "./assets/img/backbone.webp", w: 1800, h: 1310,
      tabEn: "Backbone Saliency", tabZh: "特征响应对比",
      titleEn: "Feature Response Saliency Across Localization Formulations", titleZh: "不同粗定位范式下的特征响应可视化",
      capEn: "Existence discrimination focuses high-level saliency squarely on target regions while suppressing distracting background clutter, staying invariant as target layouts deform.",
      capZh: "由于模型学习的是“目标是否存在”而非“目标簇长什么形状”，高层特征响应能够更精准地聚焦目标区域并有效抑制无关背景干扰。"
    },
    {
      id: "refiner_baseline", src: "./assets/img/refiner-baseline.webp", w: 1800, h: 1473,
      tabEn: "Across Detectors", tabZh: "跨检测器泛化",
      titleEn: "ARFR Refinement Across 5 Baseline Detectors", titleZh: "ARFR 在五种不同基准检测器上的自适应细化",
      capEn: "Red solid boxes mark raw GEDM cells and blue dashed boxes show ARFR-refined scopes across FCOS, TOOD, DDOD, ATSS, and GFL — confirming detector-agnostic context allocation.",
      capZh: "红色实线框为 GEDM 初始网格，蓝色虚线框为 ARFR 细化后的观察窗口。跨 FCOS、TOOD、DDOD、ATSS 与 GFL 五种检测器均能稳定将僵硬网格转化为形态自适应窗口。"
    },
    {
      id: "refiner_rl", src: "./assets/img/refiner-rl.webp", w: 1800, h: 1842,
      tabEn: "Across RL Policies", tabZh: "跨强化学习算法",
      titleEn: "Scope Refinement Across PPO, SAC, TRPO, and GRPO", titleZh: "PPO / SAC / TRPO / GRPO 四种策略优化算法可视化对比",
      capEn: "All policy optimizers break rigid grid boundaries and discover context-preserving scopes, proving gains arise from the detection-reward formulation rather than a specific RL algorithm.",
      capZh: "四种强化学习算法均能突破固定网格束缚并探索有利于下游检测的观察窗口，表明收益源于“下游检测增益驱动奖励”的建模本身，而不依赖单一 RL 算法。"
    },
    {
      id: "cluster_comp", src: "./assets/img/cluster-comparison.webp", w: 1600, h: 2618,
      tabEn: "Cluster Regimes", tabZh: "聚集度分布示例",
      titleEn: "Representative Scenes Stratified by Cluster Degree (CD)", titleZh: "按聚集度（Cluster Degree）划分的典型红外场景对比",
      capEn: "Visual illustration of how Cluster Degree stratifies real-world infrared imagery from loose low-CD scenes to compact, crowded high-CD target aggregates.",
      capZh: "展示了 Cluster Degree 如何将真实红外场景从松散低聚集度（Low-CD）到混合中聚集度（Mid-CD）再到紧密高聚集度（High-CD）进行定量分层。"
    }
  ]
};
