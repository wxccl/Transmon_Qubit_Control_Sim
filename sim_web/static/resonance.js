"use strict";

function profileValues(tuned) {
  const values = Object.fromEntries(schema.fields.map((f) => [f.key, f.value]));
  if (tuned === "source") Object.assign(values, schema.source_calibration.parameters);
  else if (tuned) Object.assign(values, schema.calibration.parameters);
  return values;
}

function matchesProfile(tuned) {
  return Object.entries(profileValues(tuned)).every(([k, v]) => d[k] === v);
}

function profileName() {
  if (matchesProfile("source")) return "加拟合源端非谐性";
  if (matchesProfile(true)) return "五模标定";
  if (matchesProfile(false)) return "表值作裸频";
  return "自定义";
}

function setProfile(tuned) {
  Object.assign(d, profileValues(tuned));
  for (const [key, value] of Object.entries(d)) {
    const input = $("f-" + key);
    input.value = value;
    input.title = "当前计算值：" + value;
  }
  alertUser("");
  recap();
}

function syncOptions() {
  $("scan").setAttribute("aria-pressed", s.sweep);
  $("single").setAttribute("aria-pressed", !s.sweep);
  $("sweep-panel").hidden = !s.sweep;
  for (const field of $("sweep-panel").querySelectorAll("input"))
    field.disabled = !s.sweep;
  const coarse = Math.round((s.end - s.start) * 1e9) / (s.step * 1000);
  $("grid-info").textContent =
    Number.isInteger(coarse) && coarse >= 4 && coarse <= 400
      ? "初扫 " +
        (coarse + 1) +
        " 点。每个局部峰用实际计算加密，最多复核三个候选峰。"
      : "区间须可被步长整除，初扫 5 至 401 点。";
  document.querySelector('label[for="f-frequency"]').textContent = s.sweep
    ? "未定位峰时的演化频率"
    : "驱动频率";
  $("profile").textContent = matchesProfile("source")
    ? "只作标定敏感性对照。五模基础配置另拟合源端非谐性到 −237 兆赫。目标端第二激发与双光子态混合，未强制拟合。"
    : matchesProfile(true)
      ? "仅拟合两条最低跃迁。五模基础配置耦合后源端非谐性约 −241.94 兆赫。"
      : matchesProfile(false)
        ? "将测量频率直接代作裸频率，用于检查耦合导致的频移。"
        : "使用本页自定义参数，切换预设会覆盖编辑。";
  for (const [id, mode] of [["tuned", true], ["original", false], ["source-fit", "source"]])
    $(id).setAttribute("aria-pressed", matchesProfile(mode));
}

function makeTable(headers, rows) {
  const wrap = element("div", undefined, "tablewrap"),
    table = element("table"),
    tr = element("tr");
  for (const header of headers) tr.append(element("th", header));
  table.append(tr);
  for (const values of rows) {
    const row = element("tr");
    for (const value of values) row.append(element("td", value));
    table.append(row);
  }
  wrap.append(table);
  return wrap;
}

function peakTable(res) {
  const panel = element("article", undefined, "card peak");
  const sweep = res.input.simulation.sweep;
  const status = {
    boundary: "最大值在边界",
    flat: "响应平坦",
    unstable: "复核未通过",
  };
  panel.append(element("h2", sweep ? "共振峰与静态频率" : "静态频率与驱动"));
  const rows = res.models.map((m) => {
    const fr = m.static.target_ghz,
      sp = m.spectrum;
    const values = [
      m.model + " 模",
      fr.toFixed(6),
      m.static.target_given_source_ghz?.toFixed(6) ?? "截断不足",
    ];
    if (sweep) {
      values.push(
        sp.peak_hz ? (sp.peak_hz / 1e9).toFixed(6) : status[sp.status],
        sp.peak_hz ? ((sp.peak_hz - 4698000000) / 1000).toFixed(1) : "—",
        sp.peak_hz ? sp.fine_step_hz / 1000 + " kHz" : "—",
      );
    } else values.push(m.frequency + " GHz");
    return values;
  });
  panel.append(
    makeTable(
      [
        "模型",
        "目标基频 / GHz",
        "源激发时 / GHz",
        ...(sweep
          ? ["扫频峰 / GHz", "偏离 4.698 / kHz", "加密步长"]
          : ["驱动频率"]),
      ],
      rows,
    ),
  );
  panel.append(
    element(
      "p",
      "目标基频取耦合态 |00⟩ 到 |01⟩ 的能量差，源激发时取 |10⟩ 到 |11⟩。论文工作点为 4.698 吉赫。" +
        (sweep
          ? "峰值按本次时长内平均非基态概率定位。步长只表示采样分辨率。"
          : ""),
      "hint",
    ),
  );
  if (sweep) {
    const excited = res.input.simulation.initial === "excited";
    const comparison = res.models.flatMap((m) => {
      const ref = excited
        ? m.static.target_given_source_ghz
        : m.static.target_ghz;
      if (!m.spectrum.peak_hz || ref == null) return [];
      const shift = (m.spectrum.peak_hz - ref * 1e9) / 1000;
      return [m.model + " 模 " + (shift > 0 ? "+" : "") + shift.toFixed(1)];
    });
    if (comparison.length)
      panel.append(
        element(
          "p",
          "扫频峰减去" +
            (excited ? "源端激发" : "源端在基态") +
            "时的静态目标跃迁（千赫）　" +
            comparison.join("　"),
          "offsets",
        ),
      );
  }
  if (sweep && res.models.some((m) => !m.spectrum.peak_hz)) {
    panel.append(
      element(
        "p",
        "未定位峰的模型按备用频率演化。若最大值在边界，请拓宽区间。",
        "cost-warn",
      ),
    );
  }
  if (
    res.models.some(
      (m) =>
        Math.min(...["10", "01", "11"].map((k) => m.static.overlaps[k] ?? 1)) <
        0.7,
    )
  ) {
    panel.append(
      element(
        "p",
        "有计算态与其他态强烈混合，请结合导出数据中的态重叠判断频率指认。",
        "cost-warn",
      ),
    );
  }
  return panel;
}

function auditTable(res) {
  const card = element("details", undefined, "card advanced");
  const summary = element("summary");
  summary.append(
    element("h2", "数值复核与器件参数"),
    element("span", "⌄", "chevron"),
  );
  card.append(summary);
  const rows = res.models.map((m) => [
    m.model + " 模",
    m.static.source_ghz.toFixed(6),
    m.static.source_alpha_mhz?.toFixed(3) ?? "—",
    m.static.target_alpha_mhz?.toFixed(3) ?? "—",
    m.static.conditional_shift_khz?.toFixed(3) ?? "—",
    m.overlap.toFixed(5),
    m.front_agreement.toExponential(2),
  ]);
  card.append(
    makeTable(
      [
        "模型",
        "源基频 / GHz",
        "源非谐性 / MHz",
        "目标非谐性 / MHz",
        "条件频移 / kHz",
        "初态重叠概率",
        "前沿概率最大核对差",
      ],
      rows,
    ),
  );
  card.append(
    element(
      "p",
      "前沿核对比较短时直接积分与周期传播在共同检查点的结果。条件频移为源端激发与源端基态下目标跃迁之差。默认五模只校准两端基频。论文源端、目标端非谐性为 −237、−226 兆赫。",
      "hint resultnote",
    ),
  );
  if (res.models.some((m) => (m.static.overlaps["02"] ?? 1) < 0.7)) {
    card.append(
      element(
        "p",
        "目标端第二激发态与其他态明显混合。非谐性依赖本征态的指认，请检查下载结果中的重叠概率。",
        "hint",
      ),
    );
  }
  if (res.input.simulation.sweep) {
    card.append(
      makeTable(
        [
          "模型",
          "总频点数",
          "初扫最大点 / GHz",
          "加严积分的概率差",
          "16 相位与 8 相位的概率差",
        ],
        res.models.map((m) => {
          const sp = m.spectrum;
          return [
            m.model + " 模",
            sp.points.length,
            (sp.coarse_peak_hz / 1e9).toFixed(6),
            sp.tight_delta?.toExponential(2) ?? "—",
            sp.sixteen_phase_mean === undefined
              ? "—"
              : Math.abs(sp.sixteen_phase_mean - sp.max_mean).toExponential(2),
          ];
        }),
      ),
    );
  }
  const s = res.input.simulation;
  card.append(
    makeTable(
      ["数值设置", "本次取值"],
      [
        [
          "源端初态",
          s.initial === "excited" ? "耦合激发态 |10⟩" : "耦合基态 |00⟩",
        ],
        ["源端驱动强度 / 相位", s.drive_mhz + " MHz / " + s.phase_deg + "°"],
        ["每端能级数 / 每模态数", s.levels + " / " + s.mode_states],
        ["联合上限 / 全场光子上限", s.joint + " / " + s.photons],
        ["目标端独立驱动", "0 MHz"],
        ["静态耦合与驱动", "保留反旋转项"],
      ],
    ),
  );
  const line = res.models
    .map((m) => m.circuit)
    .sort((a, b) => b.mode_indices.length - a.mode_indices.length)[0];
  const reference = [
    [3686, 11.6, 10.4],
    [3984, 12.2, 11.7],
    [4286, 13.2, 12.5],
    [4586, 14.9, 14],
    [4886, 15.7, 15.2],
  ];
  card.append(element("h3", "传输线与论文表 S1 的差值"));
  card.append(
    makeTable(
      ["模式", "计算频率", "频差", "源耦合差", "目标耦合差"],
      line.mode_indices.map((n, i) => {
        const ref = reference[n - 12],
          f = line.frequencies_ghz[i] * 1000;
        return [
          n,
          f.toFixed(3),
          ...(ref
            ? [
                f - ref[0],
                Math.abs(line.source_g_mhz[i]) - ref[1],
                Math.abs(line.target_g_mhz[i]) - ref[2],
              ].map((x) => x.toFixed(3))
            : ["—", "—", "—"]),
        ];
      }),
    ),
  );
  card.append(
    element(
      "p",
      "单位为兆赫。差值取模型减论文，耦合比较绝对值。表中第 16 模为外推，17、18 模缺少表列对照。使用输入的各模耦合，目标侧奇数模取负、偶数模取正。",
      "hint",
    ),
  );
  card.append(
    makeTable(
      ["部件", "参数", "本次输入", "单位"],
      schema.fields.map((f) => [
        /^\d+$/.test(f.group) ? "第 " + f.group + " 模" : f.group,
        f.label,
        res.input.device[f.key],
        f.unit || "无量纲",
      ]),
    ),
  );
  return card;
}

function renderZoom(key) {
  for (const item of document.querySelectorAll(".legend [data-mode]")) {
    item.hidden = Boolean(key && item.dataset.mode !== key);
  }
  drawPlot();
}

function drawSpectrum(cv, res) {
  const [c, w, h] = canvas2d(cv);
  const s = res.input.simulation,
    key = $("zoom")?.value;
  const models = res.models.filter((m) => !key || m.model === key);
  let xmin = s.start * 1000,
    xmax = s.end * 1000;
  if (key) {
    const peak = models[0].spectrum.peak_hz / 1e6,
      radius = s.step * 0.0015;
    xmin = Math.max(xmin, peak - radius);
    xmax = Math.min(xmax, peak + radius);
  }
  const left = key ? 76 : 52,
    right = w - (key ? 35 : 23),
    top = 32,
    bottom = h - 45;
  const max = Math.max(1e-9, ...models.map((m) => m.spectrum.max_mean));
  const min = key
    ? Math.min(
        ...models[0].spectrum.points
          .filter((p) => p.hz / 1e6 >= xmin && p.hz / 1e6 <= xmax)
          .map((p) => p.mean),
      )
    : 0;
  const span = Math.max(max - min, 1e-8);
  const ymin = key ? min - span * 0.07 : 0,
    ymax = max + span * 0.08;
  const X = (f) => left + ((right - left) * (f - xmin)) / (xmax - xmin);
  const Y = (p) => bottom - ((p - ymin) * (bottom - top)) / (ymax - ymin);
  c.font = '12px "Microsoft YaHei", sans-serif';
  c.fillStyle = "#526975";
  c.fillText("平均非基态概率", left, 16);
  for (let i = 0; i <= 5; i++) {
    const p = ymin + ((ymax - ymin) * i) / 5;
    c.beginPath();
    c.moveTo(left, Y(p));
    c.lineTo(right, Y(p));
    c.strokeStyle = "#dae5e4";
    c.stroke();
    c.textAlign = "right";
    c.fillText(String(+p.toPrecision(key ? 7 : 3)), left - 7, Y(p) + 4);
  }
  c.textAlign = "center";
  const ticks = w < 410 ? 2 : w < 550 ? 3 : 5;
  for (let i = 0; i <= ticks; i++) {
    const f = xmin + ((xmax - xmin) * i) / ticks;
    c.fillText(fmt(f, 4), X(f), bottom + 18);
  }
  c.fillText("源端驱动频率 / MHz", (left + right) / 2, h - 3);
  if (4698 >= xmin && 4698 <= xmax) {
    c.setLineDash([4, 4]);
    c.strokeStyle = "#78918d";
    c.beginPath();
    c.moveTo(X(4698), top);
    c.lineTo(X(4698), bottom);
    c.stroke();
    c.setLineDash([]);
  }
  const markers = [];
  for (const m of models) {
    c.strokeStyle = c.fillStyle = palette[m.model];
    for (const point of m.spectrum.points) {
      if (point.hz / 1e6 < xmin - 1e-9 || point.hz / 1e6 > xmax + 1e-9)
        continue;
      const x = X(point.hz / 1e6),
        y = Y(point.mean);
      markers.push({ x, y, point, model: m.model });
      c.beginPath();
      c.arc(x, y, 2.2, 0, 2 * Math.PI);
      c.fill();
      if (point.hz === m.spectrum.peak_hz) {
        c.beginPath();
        c.arc(x, y, 6.5, 0, 2 * Math.PI);
        c.lineWidth = 2;
        c.stroke();
      }
    }
  }
  const readout = cv.nextElementSibling;
  readout.textContent = "";
  cv.onpointermove = (event) => {
    const closest = markers.reduce((a, b) =>
      Math.hypot(event.offsetX - b.x, event.offsetY - b.y) <
      Math.hypot(event.offsetX - a.x, event.offsetY - a.y)
        ? b
        : a,
    );
    readout.textContent =
      closest.model +
      " 模　" +
      (closest.point.hz / 1e6).toFixed(6) +
      " MHz　平均概率 " +
      closest.point.mean.toFixed(8) +
      "　第一激发态 " +
      closest.point.mean_p1.toFixed(7) +
      "　高能级 " +
      closest.point.mean_leak.toExponential(3);
  };
  cv.onpointerleave = () => {
    readout.textContent = "";
  };
}
