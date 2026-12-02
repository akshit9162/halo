"""GSTR-3B filing as a native tool-use environment.

Each episode rebuilds its task from the row's ``seed`` and ``difficulty``, so the dataset carries no answers: the
model sees invoices only through the five filing tools, and ``submit_return`` hands the return to gst-env's grader,
which scores 13 fields to the rupee. The grade is the objective. Submitting ends the episode; a second submit is
refused; an episode that ends without one scores 0.
"""

import json
from functools import partial
from typing import Any

from gst_env.generator import DIFFICULTIES, generate_task
from gst_env.mcp_server import TOOLS as MCP_TOOLS
from gst_env.tools import FilingSession

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

ENVIRONMENT_TYPE = "gst_filing"
SYSTEM_PROMPT = (
    "You are a careful GST practitioner at a CA firm in India. Use the portal tools; amounts are whole rupees."
)

# ``_``-prefixed: Halo strips these from ``trajectory.info`` once the episode is graded, so the live session never
# rides along to Ray or the logs.
_SESSION_KEY = "_gst_session"
_NO_SESSION = {"error": "this episode has no filing task (the row carries no valid seed)"}


def _session() -> Any:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    return None if trajectory is None else trajectory.info.get(_SESSION_KEY)


def _tool_call(tool: str, json_params: tuple[str, ...], /, **args: Any) -> str:
    """Every tool of every tier: the active episode's session runs the call. Module-level (bound with
    ``functools.partial``), not a closure, so the environment pickles for Ray."""
    for key in json_params:
        # Some parsers hand a nested object or array over as its JSON text.
        if isinstance(args.get(key), str):
            try:
                args[key] = json.loads(args[key])
            except json.JSONDecodeError:
                return json.dumps({"error": f"{key} was not valid JSON"})
    session = _session()
    if session is None:
        return json.dumps(_NO_SESSION)
    return json.dumps(session.call(tool, args))


def registry_from_specs(specs: list[dict[str, Any]]) -> NativeToolRegistry:
    """Tools from gst-env specs ``{name, description, input_schema}``, the schema shown to the model as written."""
    registry = NativeToolRegistry()
    for spec in specs:
        schema = spec["input_schema"]
        properties, required = schema.get("properties", {}), schema.get("required", [])
        parameters = [
            ToolParameter(
                name=key,
                type=prop.get("type") if isinstance(prop.get("type"), str) else None,
                description=prop.get("description", key),
                enum=prop.get("enum"),
                required=key in required,
            )
            for key, prop in properties.items()
        ]
        json_params = tuple(k for k, prop in properties.items() if prop.get("type") in ("object", "array"))
        registry.register(
            NativeTool(
                name=spec["name"],
                description=spec["description"],
                parameters=parameters,
                handler=partial(_tool_call, spec["name"], json_params),
                input_schema=schema,
            )
        )
    return registry


def filing_tool_specs() -> list[dict[str, Any]]:
    """The five GSTR-3B tools as gst-env's MCP server publishes them, minus its ``episode`` id."""
    specs = []
    for spec in MCP_TOOLS:
        if spec["name"] == "new_episode":
            continue
        schema = spec["inputSchema"]
        properties = {k: v for k, v in schema["properties"].items() if k != "episode"}
        required = [r for r in schema["required"] if r != "episode"]
        specs.append(
            {
                "name": spec["name"],
                "description": spec["description"],
                "input_schema": {"type": "object", "properties": properties, "required": required},
            }
        )
    return specs


def build_registry() -> NativeToolRegistry:
    return registry_from_specs(filing_tool_specs())


def row_for_seed(seed: int, difficulty: str = "medium") -> dict[str, Any]:
    """One dataset row: the filing instructions as the prompt, and what rebuilds the task."""
    return {
        "prompt": FilingSession(generate_task(seed, difficulty)).instructions(),
        "seed": seed,
        "difficulty": difficulty,
    }


class GstEnvironment(NativeToolUseEnvironment):
    """One gst-env tier behind Halo's native tool protocol. A subclass names its tools and builds an episode's session
    from the row's context; the session's own grader is the objective, and the episode ends when the session is
    done."""

    DEFAULT_MAX_TURNS = 24
    SHAPING_COMPONENTS = ("submitted",)
    # The grade is the reward. Paying per call would teach the policy to browse instead of file.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, system_prompt: str | None = None, submit_bonus: float = 0.0, **kwargs):
        """``submit_bonus`` is paid as ``reward/submitted`` for a graded filing, whatever its grade; 0 keeps it a
        metric only."""
        kwargs.pop("tool_registry", None)
        super().__init__(tool_registry=self._build_registry(), system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)
        self.submit_bonus = float(submit_bonus)

    def _build_registry(self) -> NativeToolRegistry:
        raise NotImplementedError

    def _new_session(self, context: dict[str, Any]) -> Any | None:
        """The episode's session, or ``None`` when the row cannot build one (the episode grades invalid)."""
        raise NotImplementedError

    @staticmethod
    def _seed(context: dict[str, Any]) -> int | None:
        seed = context.get("seed")
        return seed if isinstance(seed, int) and not isinstance(seed, bool) else None

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        session = self._new_session(context or {})
        if session is not None:
            trajectory.info[_SESSION_KEY] = session
            trajectory.info["gst"] = {"task_id": session.task.task_id}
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
            return self._invalid_grade(trajectory, "the row carries no valid seed: nothing to grade")
        result = session.result
        submitted = result is not None
        gst = {
            "task_id": session.task.task_id,
            "submitted": submitted,
            "reward": result["reward"] if submitted else 0.0,
            "passed": bool(result["passed"]) if submitted else False,
            "fields": result["fields"] if submitted else {},
        }
        if submitted and "process_score" in result:
            gst["process_score"] = float(result["process_score"])
        trajectory.info["gst"] = gst
        objective = min(1.0, max(0.0, float(gst["reward"])))
        return EpisodeGrade(objective, shaping={"submitted": self.submit_bonus if submitted else 0.0})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """The grader's verdict as the solve rate (every field), its partial-credit reward, the submit rate, and the
        process score where the tier checks how the work was done."""
        metrics = super().rollout_metrics(trajectory)
        gst = trajectory.info.get("gst") or {}
        if "passed" in gst:
            metrics[SOLVE_RATE_KEY] = 1.0 if gst["passed"] else 0.0
            metrics["outcome/gst_reward"] = float(gst["reward"])
            metrics["outcome/submitted"] = 1.0 if gst["submitted"] else 0.0
            if "process_score" in gst:
                metrics["outcome/process_score"] = gst["process_score"]
        return metrics


class GstFilingEnvironment(GstEnvironment):
    """GSTR-3B from invoices: five tools, 13 graded fields."""

    def _build_registry(self) -> NativeToolRegistry:
        return build_registry()

    def _new_session(self, context: dict[str, Any]) -> FilingSession | None:
        seed, difficulty = self._seed(context), context.get("difficulty", "medium")
        if seed is None or difficulty not in DIFFICULTIES:
            return None
        return FilingSession(generate_task(seed, difficulty))


def make_environment(config: dict[str, Any]) -> GstFilingEnvironment:
    return GstFilingEnvironment(**config)
