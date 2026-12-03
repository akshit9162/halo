"""The vLLM serve command for the eval and the serve flags per model family, which the training recipes' rollout
servers share."""

SERVED_ADAPTER = "gst"  # the name a served LoRA adapter answers to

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


def serve_command(
    model: str,
    adapter: str | None,
    *,
    port: int = 8000,
    seed: int = 0,
    max_model_len: int = 32768,
    tensor_parallel_size: int = 1,
    max_lora_rank: int = 64,
) -> list[str]:
    """The command Halo's vLLM image runs to serve ``model``, with ``adapter`` as ``SERVED_ADAPTER`` when given."""
    cmd = ["vllm", "serve", model, "--host", "0.0.0.0", "--port", str(port), "--seed", str(seed),
           "--max-model-len", str(max_model_len), "--tensor-parallel-size", str(tensor_parallel_size),
           *serve_flags(model)]  # fmt: skip
    if adapter:
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(max_lora_rank),
            "--lora-modules",
            f"{SERVED_ADAPTER}={adapter}",
        ]
    return cmd
