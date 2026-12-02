"""GSTR-3B filing as a native tool-use environment.

Each episode rebuilds its task from the row's ``seed`` and ``difficulty``, so the dataset carries no answers: the
model sees invoices only through the five filing tools, and ``submit_return`` hands the return to gst-env's grader,
which scores 13 fields to the rupee. The grade is the objective. Submitting ends the episode; a second submit is
refused; an episode that ends without one scores 0.
"""

import json
from typing import Any

from gst_env.generator import DIFFICULTIES, generate_task
from gst_env.mcp_server import TOOLS as MCP_TOOLS
from gst_env.tools import FilingSession

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

ENVIRONMENT_TYPE = "gst_filing"
SYSTEM_PROMPT = (
    "You are a careful GST practitioner at a CA firm in India. Use the portal tools; amounts are whole rupees."
)

# ``_``-prefixed: Halo strips these from ``trajectory.info`` once the episode is graded, so the live session never
# rides along to Ray or the logs.
_SESSION_KEY = "_gst_session"
_NO_SESSION = {"error": "this episode has no filing task (the row carries no valid seed)"}


def _session() -> FilingSession | None:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    return None if trajectory is None else trajectory.info.get(_SESSION_KEY)


def _dispatch(name: str, args: dict[str, Any]) -> str:
    session = _session()
    if session is None:
        return json.dumps(_NO_SESSION)
    return json.dumps(session.call(name, args))


# Module-level handlers, not closures: the environment pickles for Ray.
def list_invoices(kind: str, page: int = 1) -> str:
    return _dispatch("list_invoices", {"kind": kind, "page": page})


def get_invoice(invoice_id: str) -> str:
    return _dispatch("get_invoice", {"invoice_id": invoice_id})


def get_credit_ledger() -> str:
    return _dispatch("get_credit_ledger", {})


def describe_category(category: str) -> str:
    return _dispatch("describe_category", {"category": category})


def submit_return(gstr3b: Any) -> str:
    # Some parsers hand a nested object over as its JSON text.
    if isinstance(gstr3b, str):
        try:
            gstr3b = json.loads(gstr3b)
        except json.JSONDecodeError:
            return json.dumps({"error": "gstr3b was not a JSON object"})
    if not isinstance(gstr3b, dict):
        return json.dumps({"error": "gstr3b must be an object"})
    return _dispatch("submit_return", {"gstr3b": gstr3b})


_HANDLERS = {f.__name__: f for f in (list_invoices, get_invoice, get_credit_ledger, describe_category, submit_return)}


def build_registry() -> NativeToolRegistry:
    """The five filing tools, with the schemas gst-env's MCP server publishes (minus its ``episode`` id)."""
    registry = NativeToolRegistry()
    for spec in MCP_TOOLS:
        name = spec["name"]
        if name not in _HANDLERS:
            continue
        schema = spec["inputSchema"]
        properties = {k: v for k, v in schema["properties"].items() if k != "episode"}
        required = [r for r in schema["required"] if r != "episode"]
        parameters = [
            ToolParameter(
                name=key,
                type=prop.get("type"),
                description=prop.get("description", key),
                enum=prop.get("enum"),
                required=key in required,
            )
            for key, prop in properties.items()
        ]
        registry.register(
            NativeTool(
                name=name,
                description=spec["description"],
                parameters=parameters,
                handler=_HANDLERS[name],
                input_schema={"type": "object", "properties": properties, "required": required},
            )
        )
    return registry


def row_for_seed(seed: int, difficulty: str = "medium") -> dict[str, Any]:
    """One dataset row: the filing instructions as the prompt, and what rebuilds the task."""
    return {
        "prompt": FilingSession(generate_task(seed, difficulty)).instructions(),
        "seed": seed,
        "difficulty": difficulty,
    }


class GstFilingEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 24
    SHAPING_COMPONENTS = ("submitted",)
    # The grade is the reward. Paying per call would teach the policy to browse instead of file.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, system_prompt: str | None = None, submit_bonus: float = 0.0, **kwargs):
        """``submit_bonus`` is paid as ``reward/submitted`` for a submitted return, whatever its grade; 0 keeps it a
        metric only."""
        kwargs.pop("tool_registry", None)
        super().__init__(tool_registry=build_registry(), system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)
        self.submit_bonus = float(submit_bonus)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        ctx = context or {}
        seed, difficulty = ctx.get("seed"), ctx.get("difficulty", "medium")
        if isinstance(seed, int) and not isinstance(seed, bool) and difficulty in DIFFICULTIES:
            task = generate_task(seed, difficulty)
            trajectory.info[_SESSION_KEY] = FilingSession(task)
            trajectory.info["gst"] = {"task_id": task.task_id}
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        session = trajectory.info.get(_SESSION_KEY)
        if session is not None and session.done and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = action
            return StepOutcome(
                trajectory=trajectory, reward=outcome.reward, done=True, truncated=False, info=outcome.info
            )
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        session = trajectory.info.get(_SESSION_KEY)
        if session is None:
            return self._invalid_grade(trajectory, "the row carries no valid seed/difficulty: nothing to grade")
        result = session.result
        submitted = result is not None
        trajectory.info["gst"] = {
            "task_id": session.task.task_id,
            "submitted": submitted,
            "reward": result["reward"] if submitted else 0.0,
            "passed": bool(result["passed"]) if submitted else False,
            "fields": result["fields"] if submitted else {},
        }
        objective = min(1.0, max(0.0, float(trajectory.info["gst"]["reward"])))
        return EpisodeGrade(objective, shaping={"submitted": self.submit_bonus if submitted else 0.0})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """The grader's verdict as the solve rate (all 13 fields), and its partial-credit reward and submit rate."""
        metrics = super().rollout_metrics(trajectory)
        gst = trajectory.info.get("gst") or {}
        if "passed" in gst:
            metrics[SOLVE_RATE_KEY] = 1.0 if gst["passed"] else 0.0
            metrics["outcome/gst_reward"] = float(gst["reward"])
            metrics["outcome/submitted"] = 1.0 if gst["submitted"] else 0.0
        return metrics


def make_environment(config: dict[str, Any]) -> GstFilingEnvironment:
    return GstFilingEnvironment(**config)


def register() -> None:
    """Register ``gst_filing``; safe to call more than once."""
    register_environment(ENVIRONMENT_TYPE, make_environment, override=True)
