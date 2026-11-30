"""What this device can give us, detected at runtime (never assumed).

  * usable CPUs: the process affinity, narrowed by cgroup cpuset / CPU quota on Linux
  * physical cores vs logical threads (SMT), performance vs efficiency cores (Intel hybrid,
    ARM big.LITTLE) where the platform exposes them
  * RAM (total / available), GPUs (integrated or discrete), CPU frequency and thermal
    readings where readable (used to notice throttling)
Windows and Linux are both handled; anything unreadable is reported as unknown, never guessed.
`detect()` is cheap enough to re-run periodically (the CPU budget re-checks it).
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

INTEGRATED_HINTS = ("intel", "uhd", "iris", "radeon graphics", "radeon(tm) graphics", "vega", "adreno",
                    "mali", "videocore", "apple")
DISCRETE_HINTS = ("nvidia", "geforce", "rtx", "gtx", "quadro", "radeon rx", "radeon pro", "arc a")


@dataclass
class Gpu:
    name: str
    kind: str                 # integrated | discrete | unknown
    vendor: str = ""
    memory_mb: int | None = None


@dataclass
class Hardware:
    os: str
    os_release: str
    machine: str
    logical_cpus: int                     # in the machine
    usable_cpus: list[int]                # this process may run on these (affinity, cpuset)
    cpu_quota: float | None               # cgroup CPU quota in CPUs (None = unlimited / unknown)
    physical_cores: int | None
    smt: bool | None
    perf_cpus: list[int] = field(default_factory=list)     # performance cores' logical CPUs
    eff_cpus: list[int] = field(default_factory=list)      # efficiency cores' logical CPUs
    cpu_model: str = ""
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpus: list[Gpu] = field(default_factory=list)
    freq_mhz: float | None = None
    freq_max_mhz: float | None = None
    temperature_c: float | None = None
    on_battery: bool | None = None        # None: no battery (desktop) or unknown
    battery_percent: float | None = None
    notes: list[str] = field(default_factory=list)
    cores: list[list[int]] = field(default_factory=list)   # usable logical CPUs grouped by physical core

    @property
    def effective_cpus(self) -> float:
        """CPU capacity the process can actually use: affinity, capped by any cgroup quota."""
        n = float(len(self.usable_cpus))
        return min(n, self.cpu_quota) if self.cpu_quota else n

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    def summary(self) -> str:
        pe = f", {len(self.perf_cpus)} P + {len(self.eff_cpus)} E logical CPUs" if self.eff_cpus else ""
        quota = f", cgroup quota {self.cpu_quota:g} CPUs" if self.cpu_quota else ""
        gpus = "; ".join(f"{g.name} ({g.kind})" for g in self.gpus) or "none"
        return (f"{self.os} {self.os_release} {self.machine}: {self.cpu_model or 'CPU'}, "
                f"{len(self.usable_cpus)}/{self.logical_cpus} usable logical CPUs, "
                f"{self.physical_cores or '?'} physical cores, SMT {'on' if self.smt else 'off' if self.smt is False else '?'}"
                f"{pe}{quota}; RAM {self.ram_available_mb}/{self.ram_total_mb} MB free; GPU: {gpus}"
                f"{self.power_text()}")

    def power_text(self) -> str:
        # no clock speed here: on Windows psutil reports the nominal clock whatever the CPU runs at
        if self.on_battery is None:
            return "; power: mains"
        return f"; power: {'BATTERY' if self.on_battery else 'AC'} ({self.battery_percent:.0f} %)"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["effective_cpus"] = self.effective_cpus
        return d


# --------------------------------------------------------------------------- CPUs
def usable_cpus() -> list[int]:
    if hasattr(os, "sched_getaffinity"):                       # Linux: includes the cgroup cpuset
        return sorted(os.sched_getaffinity(0))
    try:
        import psutil
        return sorted(psutil.Process().cpu_affinity())
    except Exception:  # noqa: BLE001
        return list(range(os.cpu_count() or 1))


def _parse_cpu_list(text: str) -> list[int]:
    out = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(part))
    return out


def _v2_quota(f: Path) -> float | None:
    quota, period = f.read_text().split()[:2]
    return None if quota == "max" else int(quota) / int(period)


def cgroup_quota(root: Path = Path("/sys/fs/cgroup"), membership: Path = Path("/proc/self/cgroup")) -> float | None:
    """CPU quota of this process's cgroup, in CPUs; None if unlimited or unknown.

    A limit can sit on the process's own cgroup (systemd scopes and services) or on any parent,
    so the whole chain up to the mount root is read and the tightest one wins. Inside a container
    the container's cgroup is usually the mount root itself."""
    found = []
    try:
        v2 = ""
        if membership.is_file():
            v2 = next((line[3:] for line in membership.read_text().splitlines() if line.startswith("0::")), "")
        here = root / v2.strip().lstrip("/")
        for d in (here, *here.parents):
            f = d / "cpu.max"
            if f.is_file():
                q = _v2_quota(f)
                if q:
                    found.append(q)
            if d == root:
                break
        q = root / "cpu" / "cpu.cfs_quota_us"
        period = root / "cpu" / "cpu.cfs_period_us"
        if q.is_file() and period.is_file() and int(q.read_text()) > 0:       # cgroup v1
            found.append(int(q.read_text()) / int(period.read_text()))
    except (OSError, ValueError):
        pass
    return min(found) if found else None


def _windows_core_classes() -> tuple[list[int], list[int], int | None, bool | None, list[list[int]]]:
    """(perf logical CPUs, efficiency logical CPUs, physical cores, SMT, CPUs per core) from
    GetLogicalProcessorInformationEx(RelationProcessorCore): EfficiencyClass per core (higher =
    faster core; hybrid parts report two classes)."""
    class GROUP_AFFINITY(ctypes.Structure):
        _fields_ = [("Mask", ctypes.c_size_t), ("Group", ctypes.c_ushort), ("Reserved", ctypes.c_ushort * 3)]

    class PROCESSOR_RELATIONSHIP(ctypes.Structure):
        _fields_ = [("Flags", ctypes.c_ubyte), ("EfficiencyClass", ctypes.c_ubyte), ("Reserved", ctypes.c_ubyte * 20),
                    ("GroupCount", ctypes.c_ushort), ("GroupMask", GROUP_AFFINITY * 1)]

    k32 = ctypes.windll.kernel32
    size = ctypes.c_ulong(0)
    k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))      # RelationProcessorCore = 0
    buf = (ctypes.c_ubyte * size.value)()
    if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
        return [], [], None, None, []
    cores, off = [], 0
    while off < size.value:
        rel, rec_size = ctypes.cast(ctypes.byref(buf, off), ctypes.POINTER(ctypes.c_uint32 * 2)).contents
        pr = PROCESSOR_RELATIONSHIP.from_buffer(buf, off + 8)
        mask = pr.GroupMask[0].Mask
        cpus = [i + 64 * pr.GroupMask[0].Group for i in range(64) if mask >> i & 1]
        cores.append((pr.EfficiencyClass, bool(pr.Flags & 1), cpus))      # Flags & LTP_PC_SMT
        off += rec_size
    classes = sorted({c[0] for c in cores})
    smt = any(c[1] for c in cores)
    groups = [c[2] for c in cores]
    if len(classes) < 2:
        return [], [], len(cores), smt, groups
    top = classes[-1]
    perf = sorted(i for c in cores if c[0] == top for i in c[2])
    eff = sorted(i for c in cores if c[0] != top for i in c[2])
    return perf, eff, len(cores), smt, groups


def _linux_core_classes() -> tuple[list[int], list[int], int | None, bool | None, list[list[int]]]:
    """Intel hybrid exposes /sys/devices/cpu_core/cpus and cpu_atom/cpus; ARM big.LITTLE exposes
    cpu_capacity per CPU. Physical cores from the core_id/package topology."""
    perf, eff = [], []
    core, atom = Path("/sys/devices/cpu_core/cpus"), Path("/sys/devices/cpu_atom/cpus")
    if core.is_file() and atom.is_file():
        perf, eff = _parse_cpu_list(core.read_text()), _parse_cpu_list(atom.read_text())
    else:
        caps = {}
        for d in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
            f = d / "cpu_capacity"
            if f.is_file():
                caps[int(d.name[3:])] = int(f.read_text())
        if caps and len(set(caps.values())) > 1:
            top = max(caps.values())
            perf = sorted(c for c, v in caps.items() if v == top)
            eff = sorted(c for c, v in caps.items() if v != top)
    ids: dict = {}
    siblings = False
    for d in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology"):
        try:
            key = ((d / "physical_package_id").read_text().strip(), (d / "core_id").read_text().strip())
            ids.setdefault(key, []).append(int(d.parent.name[3:]))
            if len(_parse_cpu_list((d / "thread_siblings_list").read_text())) > 1:
                siblings = True
        except OSError:
            continue
    return perf, eff, (len(ids) or None), (siblings if ids else None), sorted(sorted(v) for v in ids.values())


def cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            return platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Model", "Hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


# --------------------------------------------------------------------------- GPUs
def _classify(name: str) -> str:
    n = name.lower()
    if any(h in n for h in DISCRETE_HINTS):
        return "discrete"
    if any(h in n for h in INTEGRATED_HINTS):
        return "integrated"
    return "unknown"


def detect_gpus() -> list[Gpu]:
    gpus: list[Gpu] = []
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,AdapterRAM | ConvertTo-Json -Compress"],
                capture_output=True, text=True, timeout=15, creationflags=0x08000000)   # CREATE_NO_WINDOW
            data = json.loads(out.stdout or "[]")
            for d in data if isinstance(data, list) else [data]:
                name = (d.get("Name") or "").strip()
                if not name or "basic display" in name.lower() or "remote" in name.lower():
                    continue
                ram = d.get("AdapterRAM")
                gpus.append(Gpu(name, _classify(name), (d.get("AdapterCompatibility") or "").strip(),
                                int(ram) // 2**20 if isinstance(ram, int) and ram > 0 else None))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return gpus
    vendors = {"0x8086": "Intel", "0x10de": "NVIDIA", "0x1002": "AMD", "0x13b5": "ARM", "0x5143": "Qualcomm"}
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip()
        except OSError:
            vendor = ""
        uevent = ""
        try:
            uevent = (dev / "uevent").read_text()
        except OSError:
            pass
        driver = next((l.split("=", 1)[1] for l in uevent.splitlines() if l.startswith("DRIVER=")), "")
        name = f"{vendors.get(vendor, vendor or 'GPU')} ({driver or card.name})"
        kind = "integrated" if vendor in ("0x8086", "0x13b5", "0x5143") or driver in ("vc4", "v3d", "panfrost", "lima") \
            else "discrete" if vendor == "0x10de" else "unknown"
        gpus.append(Gpu(name, kind, vendors.get(vendor, vendor)))
    if not gpus and any(Path("/dev/dri").glob("renderD*")):
        gpus.append(Gpu("render node", "unknown"))
    return gpus


# --------------------------------------------------------------------------- frequency / thermal
def frequency() -> tuple[float | None, float | None]:
    try:
        import psutil
        f = psutil.cpu_freq()
        if f:
            return float(f.current) or None, float(f.max) or None
    except Exception:  # noqa: BLE001
        pass
    return None, None


def power() -> tuple[bool | None, float | None]:
    """(on battery, charge %); (None, None) without a battery. Laptops on battery usually cap the
    CPU clock, so every measurement records this."""
    try:
        import psutil
        b = psutil.sensors_battery()
        if b is not None:
            return (not b.power_plugged) if b.power_plugged is not None else None, float(b.percent)
    except Exception:  # noqa: BLE001
        pass
    return None, None


def temperature() -> float | None:
    """Hottest CPU/package sensor in deg C (Linux); Windows needs admin rights for this, so None."""
    try:
        import psutil
        temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
        vals = [t.current for name, lst in temps.items() for t in lst
                if name in ("coretemp", "k10temp", "cpu_thermal", "soc_thermal", "x86_pkg_temp", "acpitz")]
        return max(vals) if vals else None
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- throttling
class ClockProbe:
    """How fast the CPUs are really running, to notice thermal or power throttling; readable
    without admin rights.
      Windows: the "% Processor Performance" counter (100 = the nominal clock; above is turbo)
      Linux:   kernel thermal-throttle event counters and the temperature sensors
    """

    def __init__(self):
        self._pdh = self._query = None
        self._counter = None
        self._throttle0 = self._linux_throttle_count()
        if sys.platform == "win32":
            try:
                pdh = ctypes.windll.pdh
                query, counter = ctypes.c_void_p(), ctypes.c_void_p()
                if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) == 0 and pdh.PdhAddEnglishCounterW(
                        query, r"\Processor Information(_Total)\% Processor Performance", 0,
                        ctypes.byref(counter)) == 0:
                    pdh.PdhCollectQueryData(query)
                    self._pdh, self._query, self._counter = pdh, query, counter
            except OSError:
                pass

    @staticmethod
    def _linux_throttle_count() -> int | None:
        total, seen = 0, False
        for f in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/core_throttle_count"):
            try:
                total, seen = total + int(f.read_text()), True
            except (OSError, ValueError):
                continue
        return total if seen else None

    def sample(self) -> dict:
        out: dict = dict(clock_pct=None, throttle_events=None, temp_c=temperature())
        if self._pdh is not None and self._pdh.PdhCollectQueryData(self._query) == 0:
            class Value(ctypes.Structure):
                _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]
            v = Value()
            if self._pdh.PdhGetFormattedCounterValue(self._counter, 0x200, None, ctypes.byref(v)) == 0:
                out["clock_pct"] = round(v.value, 1)
        n = self._linux_throttle_count()
        if n is not None and self._throttle0 is not None:
            out["throttle_events"] = n - self._throttle0
        return out


# --------------------------------------------------------------------------- all together
_GPU_CACHE: list[Gpu] | None = None


def detect(refresh_gpus: bool = False, usable: list[int] | None = None) -> Hardware:
    """`usable`: the CPUs the app may use, when its own affinity no longer says (the budget
    narrows the app's affinity after the first detection)."""
    global _GPU_CACHE
    import psutil
    notes = []
    if sys.platform == "win32":
        perf, eff, phys, smt, groups = _windows_core_classes()
    else:
        perf, eff, phys, smt, groups = _linux_core_classes()
    if phys is None:
        phys = psutil.cpu_count(logical=False)
    usable = sorted(usable) if usable else usable_cpus()
    quota = cgroup_quota() if sys.platform != "win32" else None
    if sys.platform == "win32":
        notes.append("Windows: no cgroup quota; CPU temperature needs admin rights (not read)")
    if _GPU_CACHE is None or refresh_gpus:
        _GPU_CACHE = detect_gpus()
    vm = psutil.virtual_memory()
    freq, fmax = frequency()
    batt, pct = power()
    return Hardware(
        os=platform.system(), os_release=platform.release(), machine=platform.machine(),
        logical_cpus=psutil.cpu_count(logical=True) or len(usable), usable_cpus=usable, cpu_quota=quota,
        physical_cores=phys, smt=smt, perf_cpus=[c for c in perf if c in usable],
        eff_cpus=[c for c in eff if c in usable], cpu_model=cpu_model(),
        ram_total_mb=vm.total // 2**20, ram_available_mb=vm.available // 2**20, gpus=list(_GPU_CACHE),
        freq_mhz=freq, freq_max_mhz=fmax, temperature_c=temperature(), on_battery=batt, battery_percent=pct,
        notes=notes, cores=[g for g in ([c for c in g if c in usable] for g in groups) if g])


if __name__ == "__main__":
    hw = detect()
    print(hw.summary())
    print(json.dumps(hw.to_dict(), indent=1))
