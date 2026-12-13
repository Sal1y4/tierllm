# Sourced by the run_*.sh scripts (from the repo root).
#   PY        python with torch + triton for tierllm         (default: python)
#   SGPY      python with sglang installed, for comparisons  (default: python)
#   NANOPY    python with nano-vllm installed                (default: python)
# Machine-specific settings (venv paths, CUDA_HOME for sglang's JIT, ...) can go
# in scripts/local_env.sh, which is git-ignored; define a shell function
# sglang_env there if sglang needs extra environment variables.
[ -f scripts/local_env.sh ] && . scripts/local_env.sh
PY=${PY:-python}
SGPY=${SGPY:-python}
NANOPY=${NANOPY:-python}
type sglang_env >/dev/null 2>&1 || sglang_env() { :; }
