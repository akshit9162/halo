"""E8 every GST tier behind one Halo environment (``environment_type: gst_mixed``), for multi-task RL in one run.

A row names its tier and seed; the episode runs that tier's session. The run's one tool schema is the union of the
tiers' tools (a shared name takes no arguments in any tier), and each episode is stamped with its tier so the trainer's
metrics split by tier.
"""

from typing import Any

from gst_env.cycle import SUMMARY_TOOL
from gst_env.cycle import TOOLS as CYCLE_TOOLS

from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.cycle_env import CYCLE_ENVIRONMENT_TYPE, GstCycleEnvironment
from halo_gst.env import ENVIRONMENT_TYPE, GstEnvironment, GstFilingEnvironment, filing_tool_specs, registry_from_specs
from halo_gst.gstr1_env import GSTR1_ENVIRONMENT_TYPE, GstGstr1Environment
from halo_gst.gstr1_env import TOOLS as GSTR1_TOOLS
from halo_gst.import_env import IMPORT_ENVIRONMENT_TYPE, GstImportEnvironment
from halo_gst.import_env import TOOLS as IMPORT_TOOLS
from halo_gst.law_env import LAW_ENVIRONMENT_TYPE, GstLawEnvironment
from halo_gst.law_env import TOOLS as LAW_TOOLS
from halo_gst.prefile_env import PREFILE_ENVIRONMENT_TYPE, GstPrefileEnvironment
from halo_gst.prefile_env import TOOLS as PREFILE_TOOLS
from halo_gst.recon_env import RECON_ENVIRONMENT_TYPE, GstReconEnvironment
from halo_gst.recon_env import TOOLS as RECON_TOOLS

MIXED_ENVIRONMENT_TYPE = "gst_mixed"
TIERS: dict[str, type[GstEnvironment]] = {
    ENVIRONMENT_TYPE: GstFilingEnvironment,
    CYCLE_ENVIRONMENT_TYPE: GstCycleEnvironment,
    PREFILE_ENVIRONMENT_TYPE: GstPrefileEnvironment,
    IMPORT_ENVIRONMENT_TYPE: GstImportEnvironment,
    GSTR1_ENVIRONMENT_TYPE: GstGstr1Environment,
    RECON_ENVIRONMENT_TYPE: GstReconEnvironment,
    LAW_ENVIRONMENT_TYPE: GstLawEnvironment,
}


def union_tool_specs() -> list[dict[str, Any]]:
    """Every tier's tools, each name once (the first tier's wording). Raises if a shared name takes different arguments
    in two tiers, since one schema could then not serve both."""
    out: dict[str, dict[str, Any]] = {}
    for spec in (
        *filing_tool_specs(),
        *CYCLE_TOOLS,
        SUMMARY_TOOL,
        *PREFILE_TOOLS,
        *IMPORT_TOOLS,
        *GSTR1_TOOLS,
        *RECON_TOOLS,
        *LAW_TOOLS,
    ):
        first = out.setdefault(spec["name"], spec)
        if first is not spec and first["input_schema"].get("properties") != spec["input_schema"].get("properties"):
            raise ValueError(f"tool {spec['name']!r} takes different arguments in two tiers; rename one")
    return list(out.values())


class GstMixedEnvironment(GstEnvironment):
    """A cycle row's ``client_summary`` picks whether its episode ends with the graded client message."""

    DEFAULT_MAX_TURNS = 40  # the cycle tier's budget; the other tiers end at their submit

    def __init__(self, **kwargs):
        self._tiers = {name: cls() for name, cls in TIERS.items()}
        self._cycle_with_summary = GstCycleEnvironment(client_summary=True)
        super().__init__(**kwargs)

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(union_tool_specs())

    def _new_session(self, context: dict[str, Any]) -> Any | None:
        name = context.get("tier")
        if name == CYCLE_ENVIRONMENT_TYPE and context.get("client_summary"):
            return self._cycle_with_summary._new_session(context)
        tier = self._tiers.get(name)
        return None if tier is None else tier._new_session(context)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        if "gst" in trajectory.info:
            trajectory.info.setdefault(EPISODE_SLICES_KEY, {})["tier"] = (context or {})["tier"]
        return trajectory


def make_mixed_environment(config: dict[str, Any]) -> GstMixedEnvironment:
    return GstMixedEnvironment(**config)
