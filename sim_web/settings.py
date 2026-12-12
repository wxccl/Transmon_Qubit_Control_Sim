"""Input schema shared by the form and the solver. UI units are explicit."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]

VERSION = "duffing-v3"
RUNS = ROOT / "runs" / VERSION
MAX_DIM = 1200
BASE = json.loads(Path(__file__).with_name("device.json").read_text(encoding="utf8"))
MODES = {"3": list(range(14, 17)), "5": list(range(12, 17)), "7": list(range(12, 19))}
DEFAULT = dict(
    modes=["5"],
    sweep=True,
    start=4.695,
    end=4.705,
    step=50,
    frequency=4.698,
    drive_mhz=45.0,
    phase_deg=0.0,
    duration=6,
    initial="excited",
    levels=4,
    mode_states=4,
    joint=4,
    photons=2,
)
PRESETS = {"基础计算": [4, 4, 4, 2], "提高精度": [5, 4, 5, 3], "收敛核验": [6, 5, 6, 4]}

FIELDS = []


def field(key, label, unit, group, low, high):
    FIELDS.append(
        dict(key=key, label=label, unit=unit, group=group, low=low, high=high, value=BASE[key])
    )


for side, label in [("source", "源端"), ("target", "目标端")]:
    field(side + "_bare_ghz", label + "裸频率", "GHz", "端点参数", 1, 10)
    field(side + "_alpha_mhz", label + "非谐系数", "MHz", "端点参数", -1000, 0)
field("target_zpf_uv", "目标端零点电压（估计）", "μV", "电压换算", 0.001, 1000)
for n in range(12, 19):
    field(f"f{n}_ghz", "模式频率", "GHz", str(n), 0.1, 20)
    field(f"gs{n}_mhz", "源端耦合", "MHz", str(n), 0, 300)
    field(f"gt{n}_mhz", "目标端耦合幅值", "MHz", str(n), 0, 300)


def validate(payload):
    if not isinstance(payload, dict) or set(payload) != {"simulation", "device"}:
        raise ValueError("需要同时提交模拟参数和器件参数。")
    s, d = payload["simulation"], payload["device"]
    if (
        not isinstance(s, dict)
        or set(s) != set(DEFAULT)
        or not isinstance(d, dict)
        or set(d) != {f["key"] for f in FIELDS}
    ):
        raise ValueError("参数不完整，请重新载入工作台。")

    def number(value, lo, hi, name, integer=False):
        if (
            type(value) not in (float, int)
            or not lo <= value <= hi
            or not math.isfinite(value)
            or (integer and int(value) != value)
        ):
            raise ValueError(f"{name}的取值范围为 {lo} 至 {hi}" + ("，须为整数。" if integer else "。"))

    if (
        not isinstance(s["modes"], list)
        or not s["modes"]
        or any(not isinstance(m, str) or m not in MODES for m in s["modes"])
        or len(set(s["modes"])) != len(s["modes"])
    ):
        raise ValueError("请至少选择一个可用的模式组合。")
    if s["initial"] not in ("ground", "excited"):
        raise ValueError("请选择有效的初始态。")
    for key, lo, hi, name in [
        ("frequency", 1, 10, "驱动频率"),
        ("duration", 0.01, 6, "演化时长"),
        ("drive_mhz", 0, 300, "源端驱动强度"),
        ("phase_deg", -360, 360, "初相位"),
    ]:
        number(s[key], lo, hi, name)
    from decimal import Decimal

    if Decimal(str(s["frequency"])) * 10**9 % 1:
        raise ValueError("驱动频率最细可指定到 1 赫兹。")
    for key, lo, hi, name in [
        ("levels", 2, 6, "每端能级数"),
        ("mode_states", 2, 6, "每模态数"),
        ("joint", 1, 6, "联合总激发上限"),
        ("photons", 0, 4, "全场光子上限"),
    ]:
        number(s[key], lo, hi, name, True)
        s[key] = int(s[key])
    if type(s["sweep"]) is not bool:
        raise ValueError("请选择计算类型。")
    if not s["sweep"]:
        for key in ("start", "end", "step"):
            s[key] = DEFAULT[key]
    else:
        number(s["start"], 1, 10, "扫频下界")
        number(s["end"], 1, 10, "扫频上界")
        number(s["step"], 5, 250, "步长（千赫）", True)
        a, b = [Decimal(str(s[k])) * 10**9 for k in ("start", "end")]
        stride = int(s["step"]) * 1000
        if a % 1 or b % 1 or b <= a or (b - a) % stride or not 4 <= (b - a) / stride <= 400:
            raise ValueError("请使用整数赫兹的起止频率，区间须可被步长整除，共 5 至 401 点。")
    from basis import dimension

    for m in s["modes"]:
        dim = dimension(len(MODES[m]), s["levels"], s["mode_states"], s["joint"], s["photons"])
        if dim > MAX_DIM:
            raise ValueError(f"{m} 模为 {dim} 维，超出 {MAX_DIM} 维限制，请降低截断。")
    for f in FIELDS:
        number(d[f["key"]], f["low"], f["high"], f["label"])
    for side in ("source", "target"):
        if (
            d[side + "_bare_ghz"] * 1000
            + (min(s["levels"] - 1, s["joint"]) - 1) * d[side + "_alpha_mhz"]
            <= 0
        ):
            raise ValueError("所选 Duffing 能级的跃迁频率必须为正，请检查裸频率和非谐系数。")
    return {**d, "drive_mhz": s["drive_mhz"], "phase_deg": s["phase_deg"]}
