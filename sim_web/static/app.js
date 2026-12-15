"use strict";
const $ = (id) => document.getElementById(id);
const pages = ["setup", "device", "results"];
const titles = ["模拟参数", "器件固定参数", "模拟结果"];
const descriptions = [
  "选择线路模式、准备初态，并设置施加在源端的微波驱动。",
  "设置两个非谐振子、每个线路模式的频率和两端的耦合强度。",
  "核对工作点与响应峰，查看目标端的演化及最初 4 纳秒。",
];
const palette = { 3: "#087b69", 5: "#376ccc", 7: "#b3562b" };
const icons = {
  layers: "M3 8l9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5",
  wave: "M2 12h4l3-8 5 16 3-10 2 2h3",
  sliders: "M4 6h5m4 0h7M4 12h10m4 0h2M4 18h3m4 0h9 M9 3v6m5 0v6M7 15v6",
};
let schema,
  s,
  d,
  result = null,
  job = null,
  state = "",
  tab = "probability",
  busy = false;
function element(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function fmt(n, digits = 6) {
  return Number(n).toLocaleString("en-US", {
    maximumFractionDigits: digits,
    useGrouping: false,
  });
}
function alertUser(message) {
  $("alert").textContent = message;
  $("alert").hidden = !message;
}
function page() {
  const p = location.hash.slice(1);
  return pages.includes(p) ? p : "setup";
}
function route() {
  const p = page(),
    i = pages.indexOf(p);
  $("step").textContent = "步骤 0" + (i + 1) + " / 03";
  $("title").textContent = $("crumb").textContent = titles[i];
  $("subtitle").textContent = descriptions[i];
  document.querySelectorAll("[data-nav]").forEach((a) => {
    a.classList.toggle("active", a.dataset.nav === p);
    if (a.dataset.nav === p) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  $("inputs").hidden = p === "results";
  $("results").hidden = p !== "results";
  $("device").hidden = p !== "device";
  $("setup").hidden = p !== "setup";
  $("back").hidden = p !== "device";
  $("next").innerHTML =
    p === "setup"
      ? "下一步：器件参数 <span>→</span>"
      : "启动模拟 <span>→</span>";
  $("next").disabled = !schema || busy;
  if (p === "results") renderResults();
  else drawCircuit();
}
function go(p) {
  if (page() === p) route();
  else location.hash = p;
}
function field(parent, obj, key, label, unit, settings = {}) {
  const box = element("div", undefined, "field"),
    title = element("label", label),
    c = element("div", undefined, "control");
  const el = element(settings.options ? "select" : "input");
  el.id = "f-" + key;
  title.htmlFor = el.id;
  if (settings.options) {
    for (const [v, name] of settings.options) {
      const opt = element("option", name);
      opt.value = v;
      el.append(opt);
    }
  } else {
    el.type = "number";
    el.step = settings.step || "any";
    el.min = settings.lo;
    el.max = settings.hi;
    el.required = true;
  }
  el.value = obj[key];
  if (settings.displayDigits) el.title = "当前计算值：" + obj[key];
  el.addEventListener("input", () => {
    obj[key] = settings.string
      ? el.value
      : el.value === ""
        ? null
        : Number(el.value);
    if (settings.displayDigits) el.title = "当前计算值：" + obj[key];
    alertUser("");
    recap();
  });
  c.append(el);
  if (unit) c.append(element("span", unit));
  box.append(title, c);
  if (settings.hint) box.append(element("small", settings.hint, "hint"));
  parent.append(box);
}
function selectInt(parent, key, label, values, hint) {
  field(parent, s, key, label, "", {
    options: values.map((v) => [v, String(v)]),
    hint,
  });
}
function setupForms() {
  for (const [k, ids] of Object.entries(schema.modes)) {
    const button = element("button", undefined, "mode");
    button.type = "button";
    button.id = "mode-" + k;
    button.append(
      element("strong", k + " 模"),
      element("small", "编号 " + ids[0] + "–" + ids.at(-1)),
    );
    button.onclick = () => {
      s.modes = s.modes.includes(k)
        ? s.modes.filter((m) => m !== k)
        : [...s.modes, k].sort();
      alertUser("");
      recap();
    };
    $("mode-options").append(button);
  }
  field($("sweep-fields"), s, "start", "起始频率", "GHz", { lo: 1, hi: 10 });
  field($("sweep-fields"), s, "end", "终止频率", "GHz", { lo: 1, hi: 10 });
  field($("sweep-fields"), s, "step", "初扫步长", "kHz", {
    lo: 5,
    hi: 250,
    step: 1,
  });
  $("scan").onclick = () => {
    s.sweep = true;
    recap();
  };
  $("single").onclick = () => {
    s.sweep = false;
    recap();
  };
  field($("drive-fields"), s, "frequency", "驱动频率", "GHz", {
    lo: 1,
    hi: 10,
  });
  field($("drive-fields"), s, "duration", "演化时长", "μs", {
    lo: 0.01,
    hi: 6,
  });
  field($("drive-fields"), s, "drive_mhz", "源端驱动强度", "MHz", {
    lo: 0,
    hi: 300,
    hint: "源端余弦项系数，45 兆赫为测试值。",
  });
  field($("drive-fields"), s, "phase_deg", "驱动初相位", "°", {
    lo: -360,
    hi: 360,
    hint: "零时刻开启并持续，目标端无直接驱动。",
  });
  field($("initial-field"), s, "initial", "系统初态", "", {
    string: true,
    options: [
      ["excited", "源端第一激发所对应的耦合本征态"],
      ["ground", "整个电路的耦合基态"],
    ],
  });
  selectInt(
    $("numerics"),
    "levels",
    "每端能级数",
    [2, 3, 4, 5, 6],
    "每个量子比特保留的状态数，含基态。",
  );
  selectInt(
    $("numerics"),
    "mode_states",
    "每模态数",
    [2, 3, 4, 5, 6],
    "每个模式保留的光子数状态数，含真空。",
  );
  selectInt($("numerics"), "joint", "联合总激发上限", [1, 2, 3, 4, 5, 6]);
  selectInt(
    $("numerics"),
    "photons",
    "全场光子上限",
    [0, 1, 2, 3, 4],
    "所有线路模式合计允许的最多光子数。",
  );
  for (const [name, values] of Object.entries(schema.presets)) {
    const b = element("button", name);
    b.onclick = () => {
      cutoffKeys.forEach((key, i) => {
        s[key] = values[i];
        $("f-" + key).value = values[i];
      });
      alertUser("");
      recap();
    };
    $("presets").append(b);
  }
  $("tuned").onclick = () => setProfile(true);
  $("source-fit").onclick = () => setProfile("source");
  $("original").onclick = () => setProfile(false);
  for (const [group, hint] of [
    [
      "端点参数",
      "裸频率是进入哈密顿量的频率，耦合后的跃迁频率在结果页给出。非谐系数为第二个跃迁频率减去第一个。",
    ],
    [
      "传输线模式与耦合",
      "按模式号直接输入。第 12–16 模默认取自补充表 S1，其中第 16 模为论文外推。第 17、18 模由本程序按第 12–15 模线性外推。目标端耦合自动按奇数取负、偶数取正。",
    ],
    [
      "电压换算",
      "只影响电压读数，不影响概率和峰频。4.36 微伏为目标端零点电压估计，未标定读出链。",
    ],
  ]) {
    const card = element("article", undefined, "card"),
      head = element("div", undefined, "cardhead");
    head.append(element("h2", group));
    card.append(head, element("p", hint, "note"));
    const groups =
      group === "传输线模式与耦合"
        ? ["12", "13", "14", "15", "16", "17", "18"]
        : [group];
    for (const g of groups) {
      const isMode = groups.length > 1;
      const grid = element(
        "div",
        undefined,
        isMode ? "formgrid mode-row" : "formgrid",
      );
      if (isMode) {
        grid.dataset.index = g;
        grid.append(
          element(
            "strong",
            "第 " + g + " 模" + (+g >= 16 ? " *" : ""),
            "mode-num",
          ),
        );
      }
      for (const f of schema.fields.filter((f) => f.group === g)) {
        field(grid, d, f.key, f.label, f.unit, {
          lo: f.low,
          hi: f.high,
          displayDigits: 10,
        });
        grid.lastElementChild
          .querySelector("input")
          .setAttribute(
            "aria-label",
            (isMode ? "第 " + g + " 模 " : "") + f.label,
          );
      }
      card.append(grid);
    }
    if (groups.length > 1)
      card.append(
        element("p", "* 默认值含外推。浅灰行不参与本次计算。", "hint"),
      );
    $("device-groups").append(card);
  }
}
const cutoffKeys = ["levels", "mode_states", "joint", "photons"];
function dimension(m) {
  const max = Math.min(s.joint, s.photons);
  let n = Array(max + 1).fill(0);
  n[0] = 1;
  for (let j = 0; j < m; j++) {
    const next = n.map(() => 0);
    for (let k = 0; k <= max; k++)
      for (let a = 0; a < s.mode_states && k + a <= max; a++)
        next[k + a] += n[k];
    n = next;
  }
  let total = 0;
  for (let a = 0; a < s.levels; a++)
    for (let b = 0; b < s.levels; b++)
      for (let k = 0; k <= max && a + b + k <= s.joint; k++) total += n[k];
  return total;
}
function recap() {
  if (!schema) return;
  syncOptions();
  for (const key of Object.keys(schema.modes))
    $("mode-" + key).setAttribute("aria-pressed", s.modes.includes(key));
  $("recap").replaceChildren();
  [...$("presets").children].forEach((b, i) =>
    b.setAttribute(
      "aria-pressed",
      Object.values(schema.presets)[i].every((v, j) => s[cutoffKeys[j]] === v),
    ),
  );
  const modes = new Set(s.modes.flatMap((k) => schema.modes[k]));
  document
    .querySelectorAll(".mode-row")
    .forEach((row) =>
      row.classList.toggle("inactive", !modes.has(Number(row.dataset.index))),
    );
  const rows = [
    ["线路模型", s.modes.length ? s.modes.join(" / ") + " 模" : "尚未选择"],
    ["每端能级", s.levels + " 级"],
    s.sweep
      ? ["扫频区间", s.start + "–" + s.end + " GHz"]
      : ["驱动频率", s.frequency === null ? "—" : s.frequency + " GHz"],
    ["标定预设", profileName()],
    ["演化时长", s.duration === null ? "—" : s.duration + " μs"],
    ["联合基维数", s.modes.map((k) => dimension(Number(k))).join(" / ") || "—"],
    ["仅驱动源端", s.drive_mhz === null ? "—" : s.drive_mhz + " MHz"],
  ];
  rows.forEach(([k, v]) => {
    const row = element("div");
    row.append(element("dt", k), element("dd", v));
    $("recap").append(row);
  });
  const high = s.modes.some((k) => dimension(+k) > schema.max_dim);
  $("cost").className = high ? "cost-warn" : "";
  $("cost").textContent = high
    ? "当前选择超出维数上限。请下调数值截断。"
    : s.sweep && s.modes.some((k) => dimension(+k) > 400)
      ? "高维扫频耗时较长，可先用单频演化检查收敛。"
      : "";
}
function valid(p) {
  const invalid = [...$(p).querySelectorAll("input,select")].find(
    (el) => !el.checkValidity(),
  );
  if (invalid) {
    go(p);
    requestAnimationFrame(() => {
      invalid.focus();
      invalid.reportValidity();
    });
    return false;
  }
  if (
    p === "setup" &&
    (!s.modes.length || s.modes.some((k) => dimension(+k) > schema.max_dim))
  ) {
    go(p);
    alertUser(
      !s.modes.length
        ? "请至少选择一种线路模式。"
        : "单模型联合基维数须不超过 1200，请调整截断。",
    );
    return false;
  }
  return true;
}
async function api(path, opts) {
  const resp = await fetch(path, { cache: "no-store", ...opts });
  if (!resp.ok) {
    let msg = "请求失败（" + resp.status + "）";
    try {
      msg = (await resp.json()).error || msg;
    } catch {}
    throw new Error(msg);
  }
  return resp.json();
}
async function start() {
  if (busy || !valid("setup") || !valid("device")) return;
  if (!s.sweep) {
    for (const k of ["start", "end", "step"])
      if (s[k] === null) s[k] = schema.simulation[k];
  }
  busy = true;
  $("next").disabled = true;
  alertUser("");
  try {
    const data = await api("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ simulation: s, device: d }),
    });
    job = data.id;
    sessionStorage.setItem("duffing-v3-latest", job);
    history.replaceState(null, "", "?run=" + job + "#device");
    tab = s.sweep ? "spectrum" : "probability";
    state = "running";
    statusText = "正在准备本地求解器";
    fraction = 0;
    result = null;
    go("results");
    await poll(job);
  } catch (err) {
    busy = false;
    $("next").disabled = false;
    alertUser(err.message);
  }
}
let statusText = "",
  fraction = 0;
async function poll(id) {
  try {
    const x = await api("/api/runs/" + id + "/status");
    if (id !== job) return;
    if (x.state === "done") {
      result = await api("/api/runs/" + id + "/result");
      state = "done";
      busy = false;
    } else {
      state = x.state;
      busy = state === "running";
      statusText = x.message;
      fraction = (x.done || 0) / (x.total || 1);
    }
    if (page() === "results") renderResults();
    $("next").disabled = busy;
    if (busy) setTimeout(() => poll(id), 1100);
  } catch (err) {
    busy = false;
    state = "network";
    statusText = err.message;
    $("next").disabled = false;
    if (page() === "results") renderResults();
  }
}
function renderResults() {
  const body = $("result-body");
  body.replaceChildren();
  if (!result) {
    const card = element("article", undefined, "card empty"),
      running = state === "running";
    card.append(
      element(
        "h2",
        running
          ? "模拟运行中"
          : state === "error"
            ? "计算未完成"
            : state === "network"
              ? "结果暂时无法读取"
              : "尚无本次模拟结果",
      ),
      element(
        "p",
        statusText ||
          (running
            ? "正在启动求解器。"
            : "完成前两页设置后，可在这里查看真实计算结果。"),
      ),
    );
    if (running) {
      const pr = element("progress");
      if (fraction > 0) pr.value = fraction;
      pr.max = 1;
      card.append(pr);
    } else {
      const b = element(
        "button",
        state === "network" ? "重新读取" : "设置模拟参数",
        "secondary",
      );
      b.onclick = () => (state === "network" ? poll(job) : go("setup"));
      card.append(b);
    }
    body.append(card);
    return;
  }
  const sim = result.input.simulation;
  if (!sim.sweep && tab === "spectrum") tab = "probability";
  const stack = element("div", undefined, "stack");
  body.append(stack);
  const heading = element("div", undefined, "resultbar");
  heading.append(
    element(
      "h2",
      (sim.sweep ? sim.start + "–" + sim.end : sim.frequency) +
        " GHz · " +
        sim.duration +
        " 微秒",
    ),
  );
  const tools = element("div", undefined, "toolrow"),
    other = element("button", "修改参数", "secondary"),
    download = element("a", "下载数据与参数 ↓", "primary");
  other.onclick = () => go("setup");
  download.href = "/api/runs/" + job + "/download";
  tools.append(other, download);
  heading.append(tools);
  stack.append(heading);
  stack.append(peakTable(result));
  const panel = element("article", undefined, "card"),
    tabs = element("div", undefined, "tabs");
  const labels = {
    ...(sim.sweep ? { spectrum: "近共振频谱" } : {}),
    probability: "非基态概率",
    first: "第一激发态",
    leakage: "高能级泄漏",
    voltage: "电压包络",
    front_probability: "前沿概率差",
    front_voltage: "前沿电压差",
  };
  panel.append(element("h2", "目标端响应"), tabs);
  for (const [k, text] of Object.entries(labels)) {
    const b = element("button", text, k === tab ? "active" : "");
    b.setAttribute("aria-pressed", k === tab);
    b.onclick = () => {
      tab = k;
      renderResults();
    };
    tabs.append(b);
  }
  const legend = element("div", undefined, "legend");
  if (tab === "spectrum" && result.models.some((m) => m.spectrum.peak_hz)) {
    const zoom = element("select", undefined, "zoom");
    zoom.id = "zoom";
    zoom.setAttribute("aria-label", "局部峰放大");
    const all = element("option", "全部扫频点");
    all.value = "";
    zoom.append(all);
    for (const m of result.models) {
      if (!m.spectrum.peak_hz) continue;
      const option = element("option", "放大 " + m.model + " 模峰顶");
      option.value = m.model;
      zoom.append(option);
    }
    zoom.onchange = () => renderZoom(zoom.value);
    legend.append(zoom);
  }
  for (const m of result.models) {
    const item = element("span"),
      color = element("i");
    item.dataset.mode = m.model;
    color.style.background = palette[m.model];
    item.append(
      color,
      document.createTextNode(
        m.model +
          " 模" +
          (tab === "spectrum" ? "" : " · " + m.frequency.toFixed(7) + " GHz"),
      ),
    );
    legend.append(item);
  }
  panel.append(legend);
  const canvas = element("canvas", undefined, "chart");
  canvas.id = "chart";
  canvas.role = "img";
  canvas.setAttribute("aria-label", labels[tab]);
  panel.append(canvas);
  panel.append(element("div", "", "readout"));
  panel.append(
    element(
      "p",
      tab === "spectrum"
        ? "空心圈标出复算通过的峰，灰色虚线为论文工作点。放大时只显示选中模型的局部实算点，纵轴随之缩放。悬停可读取数值。"
        : tab.startsWith("front")
          ? "前 4 纳秒，逐点取驱动开启减关闭之差的绝对值并用对数显示。零值留空，有符号数据保存在下载文件中。"
          : "每四个载波周期保存一组八相位观测。概率取组内平均，非基态概率等于第一激发态概率与高能级泄漏之和。电压包络取局部电压估计的一次分量幅值。",
      "hint resultnote",
    ),
  );
  stack.append(panel);
  const metrics = element("article", undefined, "card");
  metrics.append(element("h2", "响应摘要"));
  const wrap = element("div", undefined, "tablewrap"),
    table = element("table"),
    tr = element("tr");
  [
    "线路模型",
    "维数",
    "平均非基态",
    "平均第一激发态",
    "平均高能级泄漏",
    "记录峰值概率",
    "估算峰值电压（μV）",
    "最大范数漂移",
  ].forEach((x) => tr.append(element("th", x)));
  table.append(tr);
  for (const m of result.models) {
    const row = element("tr");
    [
      m.model + " 模",
      m.dimension,
      fmt(m.mean),
      fmt(m.mean_p1),
      m.mean_leak.toExponential(3),
      fmt(m.max_probability),
      fmt(m.peak_voltage),
      m.norm_error.toExponential(2),
    ].forEach((x) => row.append(element("td", x)));
    table.append(row);
  }
  wrap.append(table);
  metrics.append(
    wrap,
    element(
      "p",
      "初态：" +
        (sim.initial === "excited"
          ? "按裸态重叠联合指认的源端激发本征态"
          : "耦合基态") +
        "。有限模式投影下的无损演化，保留反旋转项。前沿图显示短时响应，有限驻波模式不能验证严格的传播时延。",
      "hint resultnote",
    ),
  );
  stack.append(metrics);
  stack.append(auditTable(result));
  requestAnimationFrame(drawPlot);
}
function canvas2d(canvas) {
  const rect = canvas.getBoundingClientRect(),
    dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return [ctx, rect.width, rect.height];
}
function drawCircuit() {
  const canvas = $("circuit");
  if (!canvas || canvas.offsetWidth === 0) return;
  const [c, w, h] = canvas2d(canvas),
    y = h / 2;
  const x0 = 18,
    x1 = w - 18;
  function line(pts, color, width) {
    c.beginPath();
    pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }
  const a = w * 0.26,
    b = w * 0.74;
  line(
    [
      [x0, y],
      [a - 4, y],
    ],
    "#9dddc4",
    2,
  );
  line(
    [
      [b + 4, y],
      [x1, y],
    ],
    "#9dddc4",
    2,
  );
  for (const x of [a - 3, a + 3, b - 3, b + 3])
    line(
      [
        [x, y - 9],
        [x, y + 9],
      ],
      "#a8eacc",
      2,
    );
  const wave = [];
  for (let i = 0; i <= 140; i++)
    wave.push([
      a + 3 + ((b - a - 6) * i) / 140,
      y - 11 * Math.sin((i / 140) * 6 * Math.PI),
    ]);
  line(wave, "#92efd2", 2.5);
  for (const x of [x0, x1]) {
    c.fillStyle = "#264e50";
    c.fillRect(x - 11, y - 11, 22, 22);
    c.strokeStyle = "#a6dbbf";
    c.lineWidth = 1.5;
    c.strokeRect(x - 11, y - 11, 22, 22);
    line(
      [
        [x - 6, y - 6],
        [x + 6, y + 6],
      ],
      "#c4f4d9",
      1.6,
    );
    line(
      [
        [x - 6, y + 6],
        [x + 6, y - 6],
      ],
      "#c4f4d9",
      1.6,
    );
  }
}
function drawPlot() {
  const cv = $("chart");
  if (!cv || !result || !cv.offsetWidth) return;
  if (tab === "spectrum") {
    drawSpectrum(cv, result);
    return;
  }
  const [c, w, h] = canvas2d(cv),
    left = 63,
    right = w - 20,
    top = 31,
    bottom = h - 43,
    front = tab.startsWith("front"),
    prob = ["probability", "front_probability", "first", "leakage"].includes(
      tab,
    );
  const data = result.models;
  let lo = Infinity,
    hi = -Infinity;
  for (const m of data)
    for (const val of m[tab]) {
      const y = front ? Math.abs(val) : val;
      if (front && y === 0) continue;
      const z = front ? Math.log10(y) : y;
      lo = Math.min(lo, z);
      hi = Math.max(hi, z);
    }
  const empty = !Number.isFinite(lo);
  if (empty) {
    lo = -12;
    hi = 0;
  } else if (front) {
    lo = Math.floor(lo);
    hi = Math.max(lo + 1, Math.ceil(hi));
  } else {
    lo = Math.min(0, lo);
    hi = Math.max(hi * 1.05, lo + 1e-12);
  }
  const xmax = front ? 4 : result.input.simulation.duration;
  const X = (t) => left + ((right - left) * t) / xmax,
    Y = (v) => bottom - ((bottom - top) * (v - lo)) / (hi - lo);
  c.font = '12px "Microsoft YaHei", sans-serif';
  c.fillStyle = "#4d646e";
  c.textAlign = "left";
  c.fillText(
    front
      ? prob
        ? "概率差绝对值"
        : "电压差绝对值 / μV"
      : prob
        ? {
            probability: "非基态概率",
            first: "第一激发态概率",
            leakage: "第二及以上激发态概率",
          }[tab]
        : "估算电压包络 / μV",
    left,
    16,
  );
  for (let i = 0; i <= 5; i++) {
    const y = bottom + ((top - bottom) * i) / 5,
      val = lo + ((hi - lo) * i) / 5;
    c.strokeStyle = "#e0e8e6";
    c.beginPath();
    c.moveTo(left, y);
    c.lineTo(right, y);
    c.stroke();
    c.fillStyle = "#51646c";
    c.textAlign = "right";
    c.fillText(
      front
        ? (10 ** val).toExponential(0)
        : Number(val.toPrecision(3)).toString(),
      left - 8,
      y + 4,
    );
    const x = left + ((right - left) * i) / 5;
    c.textAlign = "center";
    c.fillText(fmt((xmax * i) / 5, 3), x, bottom + 18);
  }
  c.fillText(
    front ? "驱动开启后的时间 / ns" : "驱动开启后的时间 / μs",
    (left + right) / 2,
    h - 2,
  );
  c.save();
  c.beginPath();
  c.rect(left, top, right - left, bottom - top);
  c.clip();
  for (const m of data) {
    const ts = front ? m.front_time : m.time,
      values = m[tab];
    c.strokeStyle = palette[m.model];
    c.lineWidth = 1.6;
    c.beginPath();
    let started = false;
    for (let i = 0; i < ts.length; i++) {
      const v = values[i];
      if (front && v === 0) {
        started = false;
        continue;
      }
      const x = X(ts[i]),
        y = Y(front ? Math.log10(Math.abs(v)) : v);
      if (!started) {
        c.moveTo(x, y);
        started = true;
      } else c.lineTo(x, y);
    }
    c.stroke();
  }
  c.restore();
  if (empty) {
    c.textAlign = "center";
    c.fillStyle = "#46695c";
    c.fillText("全部差值为零", (left + right) / 2, (top + bottom) / 2);
  }
}
async function init() {
  for (const e of document.querySelectorAll("[data-icon]"))
    e.innerHTML =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
      icons[e.dataset.icon] +
      '"/></svg>';
  route();
  try {
    schema = await api("/api/settings");
    if (schema.version !== "duffing-v3" || !schema.source_calibration)
      throw Error("旧版服务，请重启新版工作台（端口 8793）。");
    s = structuredClone(schema.simulation);
    d = profileValues(true);
    const requested = new URLSearchParams(location.search).get("run");
    job =
      requested && /^[a-f0-9]{32}$/.test(requested)
        ? requested
        : sessionStorage.getItem("duffing-v3-latest");
    if (job) {
      try {
        const st = await api("/api/runs/" + job + "/status");
        if (st.state === "done") {
          result = await api("/api/runs/" + job + "/result");
          s = structuredClone(result.input.simulation);
          d = structuredClone(result.input.device);
          state = "done";
        } else {
          state = st.state;
          busy = state === "running";
          statusText = st.message;
        }
      } catch {
        job = null;
        sessionStorage.removeItem("duffing-v3-latest");
      }
    }
    tab = s.sweep ? "spectrum" : "probability";
    setupForms();
    recap();
    $("server").innerHTML = "<i></i>求解器已连接";
    route();
    if (busy) poll(job);
  } catch (err) {
    $("server").className = "server off";
    $("server").textContent = "连接失败";
    alertUser("工作台初始化失败：" + err.message);
  }
}
window.addEventListener("hashchange", () => {
  alertUser("");
  route();
  window.scrollTo(0, 0);
});
window.addEventListener("resize", () => {
  drawCircuit();
  drawPlot();
});
$("next").onclick = () => {
  if (page() === "setup") {
    if (valid("setup")) go("device");
  } else start();
};
$("back").onclick = () => go("setup");
init();
