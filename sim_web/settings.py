"""Input schema shared by the form and the solver. UI units are explicit."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
STANDARD = Path(__file__).with_name("device.json")
BASE = json.loads(STANDARD.read_text(encoding="utf-8"))
MODES = {"3": list(range(14, 17)), "5": list(range(12, 17)), "7": list(range(12, 19))}
DEFAULT = dict(
    modes=["5"],
    sweep=True,
    start=4.695,
    end=4.705,
    step=50,
    frequency=4.698,
    charge=BASE["drive_charge_product_C"] / 1e-21,
    duration=6,
    initial="excited",
    levels=4,
    mode_states=4,
    joint=4,
    photons=2,
    cells=4096,
)


def device_field(key, label, unit, scale, group, low, high):
    return dict(
        key=key,
        label=label,
        unit=unit,
        scale=scale,
        group=group,
        low=low,
        high=high,
        value=BASE[key] / scale,
    )


FIELDS = []
for prefix, group in [("source", "源端量子比特"), ("target", "目标端量子比特")]:
    for suffix, label, unit, scale, low, high in [
        ("EJ_GHz", "约瑟夫森能量 ÷ 普朗克常数", "GHz", 1, 1, 50),
        ("EC_reference_GHz", "充电能量 ÷ 普朗克常数", "GHz", 1, 0.05, 1),
        ("coupling_capacitance_F", "与传输线的耦合电容", "fF", 1e-15, 0.01, 50),
        ("CPW_delay_ns", "片上波导单程时间", "ps", 0.001, 1, 500),
        ("CPW_Z_ohm", "片上波导阻抗", "Ω", 1, 10, 300),
        ("bond_inductance_H", "键合线电感", "nH", 1e-9, 0, 10),
    ]:
        FIELDS.append(device_field(prefix + "_" + suffix, label, unit, scale, group, low, high))
FIELDS += [
    device_field("coax_length_m", "同轴电缆长度", "cm", 0.01, "同轴传输线", 5, 150),
    device_field("coax_epsilon_relative", "相对介电常数", "", 1, "同轴传输线", 1, 15),
    device_field("coax_inner_diameter_m", "内导体直径", "mm", 0.001, "同轴传输线", 0.05, 5),
    device_field("coax_outer_inner_diameter_m", "外导体内径", "mm", 0.001, "同轴传输线", 0.1, 15),
    device_field("drive_capacitance_F", "源端驱动端口电容", "fF", 1e-15, "驱动端口", 0.01, 30),
]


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
        ("charge", 0, 50, "端口电荷幅值"),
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
    if s["cells"] not in (512, 1024, 2048, 4096):
        raise ValueError("请选择支持的空间网格。")
    s["cells"] = int(s["cells"])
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
    cfg = BASE.copy()
    for f in FIELDS:
        value = d[f["key"]]
        number(value, f["low"], f["high"], f["label"])
        cfg[f["key"]] = BASE[f["key"]] if value == f["value"] else value * f["scale"]
    if cfg["coax_outer_inner_diameter_m"] <= cfg["coax_inner_diameter_m"]:
        raise ValueError("外导体内径必须大于内导体直径。")
    for side in ("source", "target"):
        total = (1.602176634e-19) ** 2 / (
            2 * 6.62607015e-34 * 1e9 * cfg[side + "_EC_reference_GHz"]
        )
        load = cfg[side + "_coupling_capacitance_F"] + (
            cfg["drive_capacitance_F"] if side == "source" else 0
        )
        if load >= total:
            raise ValueError("耦合电容及端口电容之和须小于对应端点总电容。")
    cfg["drive_frequency_GHz"] = s["frequency"]
    cfg["drive_charge_product_C"] = s["charge"] * 1e-21
    return cfg
