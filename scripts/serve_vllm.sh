#!/usr/bin/env bash
# Serve the model for the eval exactly as the paper's runs served it (2 x H100 80GB).
#
# The eval used vLLM 0.27.2rc1.dev76+g6adad0876 (nightly wheel below) with NO tool parser, NO reasoning
# parser and the checkpoint's own chat template. The agent loop sends tool_choice "none" and reads the
# <function=...> calls out of the message content itself; the reasoning stays inline in the content and goes
# back into the prompt on later turns. Do not add --tool-call-parser or --reasoning-parser for this eval.
#
#   pip install "vllm @ https://wheels.vllm.ai/6adad08767583f52eb4d2122111af0bf638ed5e6/vllm-0.27.2rc1.dev76%2Bg6adad0876-cp38-abi3-manylinux_2_28_x86_64.whl"
#   pip install -r requirements/cuda-13.0-build-tools.txt
#   pip install "flashinfer-jit-cache==0.6.16.post3+cu130" --index-url https://flashinfer.ai/whl/cu130
#   bash scripts/serve_vllm.sh [MODEL] [PORT]
#
# The second pip line matters. Since late 2026 pip pulls CUDA 13.5 build tools (cuda-python, nvcc, crt, cccl)
# next to torch's CUDA 13.0 runtime, and vLLM then fails at startup while it compiles a flashinfer kernel:
# "CUDA compiler and CUDA toolkit headers are incompatible". The file pins those tools to 13.0.
# The third pip line installs that flashinfer kernel prebuilt. Without it, a machine with no CUDA toolkit
# (no nvcc) fails at startup with "Could not find nvcc".
#
# MODEL defaults to the Hugging Face id at REVISION, the released checkpoint. A local folder ignores REVISION.
set -euo pipefail
MODEL="${1:-ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch}"
PORT="${2:-8000}"
REVISION="${REVISION:-2ac392d7505ae52db385fe1f4089c451ff914401}"
WANT="0.27.2rc1.dev76+g6adad0876"
HAVE="$(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo none)"
if [ "$HAVE" != "$WANT" ]; then
    echo "WARNING: vLLM $HAVE is installed; the paper's runs used $WANT (see the pip line above)." >&2
fi
NVCC="$(python -c 'import importlib.metadata as m; print(m.version("nvidia-cuda-nvcc"))' 2>/dev/null || echo none)"
case "$NVCC" in
    13.0.*|none) ;;
    *) echo "WARNING: nvidia-cuda-nvcc $NVCC is installed, not 13.0; vLLM may fail to start. Run:" \
            "pip install -r requirements/cuda-13.0-build-tools.txt" >&2 ;;
esac
FI_KERNELS="$(python -c 'import importlib.metadata as m; print(m.version("flashinfer-jit-cache"))' 2>/dev/null || echo none)"
if [ "$FI_KERNELS" = none ] && [ -z "${CUDA_HOME:-}" ] && ! command -v nvcc >/dev/null && [ ! -d /usr/local/cuda ]; then
    echo "WARNING: no CUDA toolkit (nvcc) and no flashinfer-jit-cache; vLLM will fail with 'Could not find nvcc'. Run:" \
         'pip install "flashinfer-jit-cache==0.6.16.post3+cu130" --index-url https://flashinfer.ai/whl/cu130' >&2
fi
REV_ARGS=()
if [ ! -d "$MODEL" ] && [ -n "$REVISION" ]; then
    REV_ARGS=(--revision "$REVISION")
fi
exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    "${REV_ARGS[@]}" \
    --served-model-name "$MODEL" \
    --port "$PORT" \
    --tensor-parallel-size 2 \
    --max-model-len 131072 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.95 \
    --enable-prefix-caching \
    --trust-remote-code
