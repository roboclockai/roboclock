"""Inspect installed runtime metadata without importing Kit or starting a GPU app."""

from importlib.metadata import PackageNotFoundError, version


def installed_version():
    try:
        return version("isaacsim")
    except PackageNotFoundError:
        return None


def required_python(sim_version):
    if sim_version and sim_version.startswith("5.1."):
        return (3, 11)
    if sim_version and sim_version.startswith("6."):
        return (3, 12)
    return None


def require_isaac6(env_name):
    """Fail early for environments whose robot assets need Isaac Sim 6.

    The Dual ARX X5 USDs of industry and sports use the Isaac Sim 6 asset layout (rigid
    bodies nested under ``Geometry``, joints under ``Physics``). Isaac Sim 5.1 parses them
    into an articulation without joints and fails during scene construction.
    """
    sim_version = installed_version()
    if sim_version and not sim_version.startswith("6."):
        raise RuntimeError(
            f"--env {env_name} requires Isaac Sim 6.0.1 (Python 3.12); found Isaac Sim "
            f"{sim_version}. Its robot assets use the Isaac Sim 6 layout. "
            "See docs/usage.md#installation."
        )


def simulator_label():
    return f"Isaac Sim {installed_version() or 'unavailable'} / PhysX"
