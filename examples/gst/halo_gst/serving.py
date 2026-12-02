"""vLLM serve flags per model family, shared by the eval command and the rollout servers of the training recipes."""

# Matched by substring of the lowercased Hub id, first match wins. Each entry is the tool-call (and reasoning) parsing
# the family's chat template needs; without it the server returns tool calls as plain text and every episode scores 0.
SERVE_FLAGS: list[tuple[str, list[str]]] = [
    ("gpt-oss", ["--enable-auto-tool-choice", "--tool-call-parser", "openai", "--reasoning-parser", "openai_gptoss"]),
    ("qwen3", ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]),
]


def serve_flags(model: str) -> list[str]:
    name = model.lower()
    for key, flags in SERVE_FLAGS:
        if key in name:
            return list(flags)
    raise SystemExit(
        f"no vLLM tool-call flags known for {model!r}: add its family to SERVE_FLAGS in halo_gst/serving.py, "
        "or serve it yourself and pass --base_url"
    )
