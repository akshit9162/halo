"""vLLM serve flags per model family, shared by the eval command and the rollout servers of the training recipes."""

# Matched by substring of the lowercased Hub id, first match wins. Each entry is the tool-call (and reasoning) parsing
# the family's chat template needs; without it the server returns tool calls as plain text and every episode scores 0.
SERVE_FLAGS: list[tuple[str, list[str]]] = [
    # Halo's vLLM image ships these parser plugins (Dockerfile.vllm); the recipes serve gpt-oss with them.
    (
        "gpt-oss",
        [
            "--enable-auto-tool-choice",
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser",
            "gpt_oss_text",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
        ],
    ),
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
