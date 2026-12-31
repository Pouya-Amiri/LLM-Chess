# Sourced by every job script, from the repository root. Adapt it to your cluster.
if [[ -f /etc/profile.d/lmod.sh || -n "${LMOD_CMD:-}" ]] && module is-avail scicomp-python-env 2>/dev/null; then
    module load scicomp-python-env triton/2025.1-gcc   # Aalto Triton: conda and the compiler runtime
fi
ENV_DIR="${ENV_DIR:-$PWD/chess_env}"
if [[ -f "$ENV_DIR/bin/activate" && ! -d "$ENV_DIR/conda-meta" ]]; then
    source "$ENV_DIR/bin/activate"      # python -m venv
else
    source activate "$ENV_DIR"          # conda environment
fi
