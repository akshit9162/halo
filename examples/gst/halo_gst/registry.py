"""Registers every GST tier with Halo; the training wrapper and Ray workers call ``register()`` before building."""

from halo.environments.registry import register_environment
from halo_gst.cycle_env import CYCLE_ENVIRONMENT_TYPE, make_cycle_environment
from halo_gst.env import ENVIRONMENT_TYPE, make_environment
from halo_gst.gstr1_env import GSTR1_ENVIRONMENT_TYPE, make_gstr1_environment
from halo_gst.import_env import IMPORT_ENVIRONMENT_TYPE, make_import_environment
from halo_gst.law_env import LAW_ENVIRONMENT_TYPE, make_law_environment
from halo_gst.mixed_env import MIXED_ENVIRONMENT_TYPE, make_mixed_environment
from halo_gst.prefile_env import PREFILE_ENVIRONMENT_TYPE, make_prefile_environment
from halo_gst.recon_env import RECON_ENVIRONMENT_TYPE, make_recon_environment

TIERS = {
    ENVIRONMENT_TYPE: make_environment,
    CYCLE_ENVIRONMENT_TYPE: make_cycle_environment,
    PREFILE_ENVIRONMENT_TYPE: make_prefile_environment,
    IMPORT_ENVIRONMENT_TYPE: make_import_environment,
    GSTR1_ENVIRONMENT_TYPE: make_gstr1_environment,
    RECON_ENVIRONMENT_TYPE: make_recon_environment,
    LAW_ENVIRONMENT_TYPE: make_law_environment,
    MIXED_ENVIRONMENT_TYPE: make_mixed_environment,
}


def register() -> None:
    """Register every tier in ``TIERS``; safe to call more than once."""
    for name, factory in TIERS.items():
        register_environment(name, factory, override=True)
