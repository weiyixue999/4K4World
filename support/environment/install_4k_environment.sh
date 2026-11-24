#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   CONDA_BIN=/opt/miniforge3/bin/conda bash support/environment/install_4k_environment.sh
#
# CUDA_HOME may point at CUDA 12.4 or another toolkit compatible with the
# installed PyTorch wheel. The verified machine uses a CUDA 12.6 toolkit and
# PyTorch's cu124 runtime.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
conda_bin=${CONDA_BIN:-conda}
env_name=${ENV_NAME:-4k4world}

"${conda_bin}" env create -n "${env_name}" -f "${repo_root}/support/environment/environment-4k.yml"

run_in_env() {
    "${conda_bin}" run -n "${env_name}" "$@"
}

# Keep the CUDA/PyTorch ABI combination identical to the verified environment.
run_in_env python -m pip install \
    torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
run_in_env python -m pip install -r "${repo_root}/support/environment/requirements-4k.txt"

# Sparse 3D convolution backend. Pin the revision before production migration
# if future upstream changes make the default branch incompatible.
extension_root=${EXTENSION_ROOT:-"${repo_root}/.external"}
mkdir -p "${extension_root}"
if [[ ! -d "${extension_root}/FlexGEMM/.git" ]]; then
    git clone https://github.com/JeffreyXiang/FlexGEMM.git "${extension_root}/FlexGEMM"
fi
git -C "${extension_root}/FlexGEMM" checkout 6dd94a859c26ee8246888502eada3dd8ad85532e
run_in_env python -m pip install "${extension_root}/FlexGEMM" --no-build-isolation

run_in_env python "${repo_root}/support/environment/verify_4k_environment.py" \
    --project-root "${repo_root}"
