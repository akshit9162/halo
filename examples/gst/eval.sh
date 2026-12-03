# Score a model on the GST tiers with Halo's public images, on one GPU host with Docker:
#
#   bash examples/gst/eval.sh <out dir> --model Qwen/Qwen3-4B-Instruct-2507 [--adapter <hub id>] [eval_gst.py flags]
#
# vLLM serves the model in Halo's vLLM image, eval_gst.py scores every tier against it in the Halo image (the
# environments need Halo, the server needs vLLM, and no image holds both), and the server is removed on exit.
# HALO_IMAGE and VLLM_IMAGE override the images (Hopper by default), GST_EVAL_PORT the port.
set -euo pipefail

out=$(mkdir -p "$1" && cd "$1" && pwd)
shift
repo=$(cd "$(dirname "$0")/../.." && pwd)
halo_image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
vllm_image=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
port=${GST_EVAL_PORT:-8000}
server=gst-eval-vllm-$$

in_halo() {
    docker run --rm --network host -e HF_TOKEN -v "$repo:/workspace" -v "$out:/out" -w /workspace "$halo_image" "$@"
}

serve=$(in_halo python examples/gst/eval_gst.py --print_serve_command --port "$port" "$@")
docker run -d --name "$server" --gpus all --ipc host --network host -e HF_TOKEN \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e VLLM_LOGGING_LEVEL=WARNING "$vllm_image" bash -c "exec $serve" > /dev/null
trap 'docker rm -f "$server" > /dev/null' EXIT
in_halo python examples/gst/eval_gst.py --base_url "http://localhost:$port/v1" --env all --out /out "$@"
