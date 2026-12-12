"""Shared Linux CPU selection and decoder settings for replay and feedback."""
import json
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config"


def settings_for(engine):
    """Return a fresh mapping so callers can adjust SIMD to the selected CPUs."""
    family = engine.split("-", 1)[0]
    settings = json.loads((CONFIG / f"{family}.json").read_text())
    return settings["common"] | settings[engine]


def cpu_topology():
    """Map allowed Linux CPU IDs to physical (package, core) pairs."""
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical[cpu] = tuple(int((topo / field).read_text()) for field in ("physical_package_id", "core_id"))
    return physical


def physical_cpus(topology=None):
    """Choose one hardware thread from each allowed physical core."""
    if topology is None:
        topology = cpu_topology()
    representatives = {}
    for cpu, core in topology.items():
        representatives.setdefault(core, cpu)
    return list(representatives.values())
