"""gst-env's monthly cycle tier as a Halo environment (``environment_type: gst_cycle``).

The whole month on a mock portal: read the registers and the client's messages (a late one arrives after GSTR-1 is
filed), file and amend GSTR-1, accept/reject/keep pending each supplier upload in IMS, prepare GSTR-3B (auto-filled
tables locked), file it with reverse charge, reversals and cash per head. With ``client_summary`` the episode ends
only after a closing message to the client, which is graded too. The objective is gst-env's cycle grade; how the
work was done (process checks) is logged as ``outcome/process_score``.
"""

from typing import Any

from gst_env.cycle import SUMMARY_TOOL, TOOLS, CycleSession, generate_cycle_task

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs

CYCLE_ENVIRONMENT_TYPE = "gst_cycle"


def cycle_row(seed: int, client_summary: bool = False) -> dict[str, Any]:
    """One dataset row: the cycle instructions as the prompt, and the seed that rebuilds the task."""
    return {"prompt": CycleSession(generate_cycle_task(seed), client_summary).instructions(), "seed": seed}


class GstCycleEnvironment(GstEnvironment):
    DEFAULT_MAX_TURNS = 40

    def __init__(self, client_summary: bool = False, **kwargs):
        self.client_summary = bool(client_summary)
        super().__init__(**kwargs)

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs([*TOOLS, SUMMARY_TOOL] if self.client_summary else list(TOOLS))

    def _new_session(self, context: dict[str, Any]) -> CycleSession | None:
        seed = self._seed(context)
        return None if seed is None else CycleSession(generate_cycle_task(seed), self.client_summary)


def make_cycle_environment(config: dict[str, Any]) -> GstCycleEnvironment:
    return GstCycleEnvironment(**config)
