"""Registers every GST tier with Halo; the training wrapper and Ray workers call ``register()`` before building."""

from halo.environments.registry import register_environment
from halo_gst.cycle_env import CYCLE_ENVIRONMENT_TYPE, make_cycle_environment
from halo_gst.env import ENVIRONMENT_TYPE, make_environment

TIERS = {ENVIRONMENT_TYPE: make_environment, CYCLE_ENVIRONMENT_TYPE: make_cycle_environment}


def register() -> None:
    """Register ``gst_filing`` and ``gst_cycle``; safe to call more than once."""
    for name, factory in TIERS.items():
        register_environment(name, factory, override=True)
