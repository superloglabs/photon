"""Serve an FP8 27B model with vLLM on Modal, for eval_llm.py.

One deployment = one GPU = one benchmark setting, so settings run in parallel:

  BENCH_MODEL=o11y BENCH_SETTING=medium uvx modal deploy benchmarks/competitors/modal_vllm_server.py
  BENCH_MODEL=qwen BENCH_SETTING=high   uvx modal deploy benchmarks/competitors/modal_vllm_server.py

Pre-fetch weights once per model into the shared volume:

  BENCH_MODEL=o11y uvx modal run benchmarks/competitors/modal_vllm_server.py::download

Serving flags follow Grafana's tested vLLM 0.34.0 configuration for o11y-1-flash-fp8.

Requests need an API key: create a Modal secret named `photon-bench-vllm` holding
VLLM_API_KEY, and pass the same value to eval_llm.py as BENCH_API_KEY.
"""

import os
import subprocess

import modal

MODELS = {
    "o11y": "grafanalabs/o11y-1-flash-fp8",
    "qwen": "Qwen/Qwen3.8-27B-FP8",
}
MODEL_KEY = os.environ.get("BENCH_MODEL", "o11y")
SETTING = os.environ.get("BENCH_SETTING", "medium")
MODEL_ID = MODELS[MODEL_KEY]
GPU = os.environ.get("BENCH_GPU", "RTX-PRO-6000")
PORT = 8000

# Official image: prebuilt FlashInfer kernels with a matching CUDA toolkit.
image = (
    # add_python gives Modal its own runtime; `vllm` keeps the image's interpreter via its shebang.
    modal.Image.from_registry("vllm/vllm-openai:v0.34.0", setup_dockerfile_commands=["ENTRYPOINT []"], add_python="3.12")
    .uv_pip_install("huggingface_hub")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_DEEP_GEMM": "0", "BENCH_MODEL": MODEL_KEY})
)
hf_cache = modal.Volume.from_name("photon-bench-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("photon-bench-vllm-cache", create_if_missing=True)

app = modal.App(f"photon-bench-{MODEL_KEY}-{SETTING}")


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600)
def download():
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_ID)
    hf_cache.commit()
    print("downloaded", MODEL_ID, "to", path)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("photon-bench-vllm")],  # VLLM_API_KEY: vLLM rejects requests without it
    timeout=24 * 3600,
    scaledown_window=20 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=PORT, startup_timeout=40 * 60)
def serve():
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--reasoning-parser", "qwen3",
        "--speculative-config", '{"method": "qwen3_next_mtp", "num_speculative_tokens": 3}',
        "--max-model-len", "65536",
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.90",
        # Default 1024 exceeds the hybrid model's Mamba cache blocks on one 96 GB card.
        "--max-num-seqs", "64",
    ]
    subprocess.Popen(cmd)
