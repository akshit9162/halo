"""GST runs on Modal, paid from the competition credit only (every run passes halo_gst/budget.py first).

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/gst/modal_app.py::eval \\
        --model Qwen/Qwen3-4B-Instruct-2507 --env gst_filing --out results/qwen3-4b-base.json

eval: one GPU runs vLLM from Halo's vLLM image behind a tunnel guarded by a one-off API key; a CPU container from the
Halo image runs the eval loop against it (that image holds Halo's dependencies, the vLLM image does not). Both carry
hard timeouts, so a stuck run cannot outspend its reservation. This checkout's Halo, scripts and GST code are mounted
over the image's copy.
"""

import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEDGER = REPO.parent / "budget" / "ledger.jsonl"  # outside the repo: never pushed
HALO_VERSION = "1.3.0"
EVAL_GPU, EVAL_TIMEOUT_H = "H100", 2.0
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache"]

app = modal.App("halo-gst")

vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}")
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_dir(HERE / "halo_gst", "/gst/halo_gst", ignore=IGNORE)
)
halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace:/workspace/examples/gst", "HF_HOME": "/cache/hf", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(REPO / "halo", "/workspace/halo", ignore=IGNORE)
    .add_local_dir(REPO / "scripts", "/workspace/scripts", ignore=IGNORE)
    .add_local_dir(HERE, "/workspace/examples/gst", ignore=IGNORE)
)
cache = modal.Volume.from_name("halo-gst-cache", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(image=halo_image, cpu=4, memory=8192, timeout=int(EVAL_TIMEOUT_H * 3600), secrets=[hf_secret])
def eval_client(base_url: str, api_key: str, served: str, env: str, seeds: str, runs: int, seed: int) -> dict:
    import asyncio

    from halo_gst.evaluate import DEFAULT_SEEDS, evaluate, parse_seeds
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key=api_key)
    return asyncio.run(
        evaluate(
            client,
            model=served,
            seeds=parse_seeds(seeds) if seeds else DEFAULT_SEEDS[env],
            runs=runs,
            seed=seed,
            env=env,
        )
    )


@app.function(
    image=vllm_image, gpu=EVAL_GPU, timeout=int(EVAL_TIMEOUT_H * 3600), volumes={"/cache": cache}, secrets=[hf_secret]
)
def serve_and_eval(model: str, adapter: str, env: str, seeds: str, runs: int, seed: int) -> dict:
    sys.path.insert(0, "/gst")
    from halo_gst.serving import serve_flags

    key = secrets.token_urlsafe(24)
    cmd = ["vllm", "serve", model, "--port", "8000", "--api-key", key, "--seed", str(seed),
           "--max-model-len", "32768", *serve_flags(model)]  # fmt: skip
    served = model
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"gst={adapter}"]
        served = "gst"
    server = subprocess.Popen(cmd)
    try:
        import urllib.request

        deadline = time.monotonic() + 1800
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode}")
            try:
                req = urllib.request.Request(
                    "http://localhost:8000/v1/models", headers={"Authorization": f"Bearer {key}"}
                )
                if urllib.request.urlopen(req, timeout=5).status == 200:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("vLLM not ready in 30 min")
            time.sleep(5)
        cache.commit()
        with modal.forward(8000) as tunnel:
            result = eval_client.remote(tunnel.url, key, served, env, seeds, runs, seed)
    finally:
        server.terminate()
    result.update(
        {"base_model": model, "adapter": adapter or None, "gpu": EVAL_GPU, "serve_flags": serve_flags(model)}
    )
    return result


@app.local_entrypoint()
def eval(
    model: str, out: str, env: str = "gst_filing", adapter: str = "", seeds: str = "", runs: int = 3, seed: int = 0
):
    sys.path.insert(0, str(HERE))
    from halo_gst.budget import Budget

    budget = Budget(HERE / "budget.yaml", LEDGER)
    name = f"eval {env} {adapter or model}"
    gpu_run = budget.reserve("modal", name, EVAL_GPU, gpus=1, timeout_hours=EVAL_TIMEOUT_H)
    cpu_run = budget.reserve("modal", name + " (client)", "CPU", gpus=1, timeout_hours=EVAL_TIMEOUT_H)
    print(
        f"reserved ${gpu_run['usd'] + cpu_run['usd']:.2f}; modal credit left after: ${budget.remaining('modal'):.2f}"
    )
    started = time.monotonic()
    try:
        result = serve_and_eval.remote(model, adapter, env, seeds, runs, seed)
    finally:
        hours = (time.monotonic() - started) / 3600
        budget.settle(gpu_run, actual_hours=hours)
        budget.settle(cpu_run, actual_hours=hours)
        print(f"ran {hours * 60:.1f} min; modal credit left: ${budget.remaining('modal'):.2f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    print(
        f"{result['env']} {adapter or model}: pass {result['pass_rate']:.3f} "
        f"[{result['pass_ci95'][0]:.3f}, {result['pass_ci95'][1]:.3f}] n={result['n']}x{result['runs']} "
        f"errors={result['errors']} -> {out}"
    )
