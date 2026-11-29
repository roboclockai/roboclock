"""Explicit hospital task registry."""

from roboclock.envs.hospital.config import load_config, sample_episode
from roboclock.envs.hospital.tasks.bedside.autoinjector import AnaphylaxisAutoInjector
from roboclock.envs.hospital.tasks.bedside.iv_bag import IVBagSpikingHanging
from roboclock.envs.hospital.tasks.bedside.tourniquet import HaemorrhageTourniquet
from roboclock.envs.hospital.tasks.bedside.ventilator import VentilatorReconnect
from roboclock.envs.hospital.tasks.reactive.aed_response import CardiacArrest
from roboclock.envs.hospital.tasks.reactive.drug_spill import HazardousDrugSpill
from roboclock.envs.hospital.tasks.reactive.oxygen_desaturation import OxygenDesaturation
from roboclock.envs.hospital.tasks.window.bag_switch import SequentialBagSwitch
from roboclock.envs.hospital.tasks.window.bvm_ventilation import BagValveVentilation
from roboclock.envs.hospital.tasks.window.drip_chamber import DripChamberLevel

# Ward throughput tasks C1-C4 (scene-02 left ward, two arms).
WARD_TASKS = {
    "C1": "roboclock.envs.hospital.tasks.ward.pharmacy_order_bins:PharmacyOrderBins",
    "C2": "roboclock.envs.hospital.tasks.ward.instrument_tray_sort:InstrumentTraySort",
    "C3": "roboclock.envs.hospital.tasks.ward.crash_cart_vials:CrashCartVials",
    "C4": "roboclock.envs.hospital.tasks.ward.blood_tube_triage:BloodTubeTriage",
}


def ward_task_class(task_id):
    from importlib import import_module

    module, name = WARD_TASKS[task_id].split(":")
    return getattr(import_module(module), name)


# A1-A2 process windows (act while a monitored quantity is inside its band), the A3 ventilation
# rhythm (one bag squeeze inside each breath window), A4 and B1-B6 reactions (a response limit
# from the instruction or from a seeded event), C1-C4 ward throughput.
TASKS = {
    cls.task_id: cls
    for cls in (
        DripChamberLevel,
        SequentialBagSwitch,
        BagValveVentilation,
        IVBagSpikingHanging,
        OxygenDesaturation,
        CardiacArrest,
        HazardousDrugSpill,
        VentilatorReconnect,
        AnaphylaxisAutoInjector,
        HaemorrhageTourniquet,
    )
}
TASKS.update({task_id: ward_task_class(task_id) for task_id in WARD_TASKS})


def make_task(task_id: str, difficulty="easy", seed=0, config=None):
    config = config or load_config()
    tasks = {key: cls for key, cls in TASKS.items() if key in config["tasks"]}
    matches = [cls for key, cls in tasks.items() if task_id in (key, cls.name)]
    if not matches:
        raise ValueError(f"Unknown task {task_id!r}; choose one of {', '.join(tasks)}")
    cls = matches[0]
    return cls(sample_episode(cls.task_id, difficulty, seed, config))
