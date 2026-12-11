# Third-party notices

This project is licensed under the Apache License 2.0 (see
[`LICENSE.md`](LICENSE.md), matching `license = "Apache-2.0"` in `pyproject.toml`).

That licence does **not** extend to the third-party binary packages an install
fetches, some of which are proprietary. This file records the ones whose terms are
more restrictive than Apache-2.0, so anyone redistributing a built environment or
container image knows what they are redistributing.

## NVIDIA CUDA libraries: proprietary

A GPU install of PyTorch brings NVIDIA's CUDA libraries as `nvidia-*` packages. Every one
of them below declares `LicenseRef-NVIDIA-Proprietary` (older releases write `NVIDIA
Proprietary Software`), except NVTX and the NVML bindings. Each package ships NVIDIA's terms
as `License.txt` in its `.dist-info` directory: read that file for the governing terms.
NVIDIA distributes cuDNN under a separate cuDNN Software License Agreement.

Which set an install gets depends on the PyTorch build (see [How they arrive](#how-they-arrive)):

| provides | CUDA 13 (PyTorch from PyPI, `cu130` extra) | CUDA 12.6 (`cu126` extra) | licence |
|---|---|---|---|
| cuBLAS dense linear algebra, behind most matrix products including attention | `nvidia-cublas` | `nvidia-cublas-cu12` | proprietary |
| cuDNN deep-learning primitives, behind fused attention kernels | `nvidia-cudnn-cu13` | `nvidia-cudnn-cu12` | proprietary |
| cuSPARSELt structured sparse matrix products | `nvidia-cusparselt-cu13` | `nvidia-cusparselt-cu12` | proprietary |
| cuSPARSE sparse linear algebra | `nvidia-cusparse` | `nvidia-cusparse-cu12` | proprietary |
| cuSOLVER dense and sparse solvers | `nvidia-cusolver` | `nvidia-cusolver-cu12` | proprietary |
| cuFFT fast Fourier transforms | `nvidia-cufft` | `nvidia-cufft-cu12` | proprietary |
| cuRAND random number generation | `nvidia-curand` | `nvidia-curand-cu12` | proprietary |
| cuFile GPUDirect Storage I/O | `nvidia-cufile` | `nvidia-cufile-cu12` | proprietary |
| CUDA runtime | `nvidia-cuda-runtime` | `nvidia-cuda-runtime-cu12` | proprietary |
| NVRTC runtime compiler | `nvidia-cuda-nvrtc` | `nvidia-cuda-nvrtc-cu12` | proprietary |
| CUPTI profiling interface | `nvidia-cuda-cupti` | `nvidia-cuda-cupti-cu12` | proprietary |
| nvJitLink link-time optimisation | `nvidia-nvjitlink` | `nvidia-nvjitlink-cu12` | proprietary |
| NCCL collective communication | `nvidia-nccl-cu13` | `nvidia-nccl-cu12` | proprietary |
| NVSHMEM GPU shared memory | `nvidia-nvshmem-cu13` | `nvidia-nvshmem-cu12` | proprietary |
| NVTX profiling annotations | `nvidia-nvtx` | `nvidia-nvtx-cu12` | Apache 2.0 |

`nvidia-ml-py`, the NVML bindings, is BSD-licensed and installed with either build.
`cuda-bindings` and `cuda-pathfinder`, the Python bindings PyTorch loads CUDA through, are
Apache 2.0.

Licences change between releases: NCCL, for one, was BSD-3-Clause in earlier `cu12`
releases. Re-check after a dependency upgrade rather than trusting this table.

`triton` is MIT-licensed. It compiles to NVIDIA PTX but is not itself proprietary.

## How they arrive

Through `torch`, which `accelerate` requires and the `cpu`, `cu126` and `cu130` extras pin to a
build. `torch` requires cuDNN, cuSPARSELt, NCCL and NVSHMEM itself. It gets the other libraries
through `cuda-toolkit`, NVIDIA's metapackage for them, which declares no licence of its own.

- **PyTorch from PyPI**, which an install without an extra gets on Linux x86-64, is built
  for CUDA 13 and brings the CUDA 13 packages.
- **The `cu130` extra** takes PyTorch from PyTorch's CUDA 13.0 index, which brings the same
  CUDA 13 packages.
- **The `cu126` extra** takes PyTorch from PyTorch's CUDA 12.6 index, which brings the
  CUDA 12.6 packages.
- **The `cpu` extra** takes the CPU-only build and brings none of them.

## Attention kernel backends

Fused attention dispatches through
`torch.nn.functional.scaled_dot_product_attention`. Which kernel runs on NVIDIA
hardware depends on the backend:

- With `use_flash_attention: True`, the transformer forces `SDPBackend.FLASH_ATTENTION`.
  Its kernels are FlashAttention (BSD-3-Clause), compiled into the `torch` wheel from
  PyTorch's own source.
- Otherwise PyTorch picks the backend. The memory-efficient backend is also built from
  PyTorch's source. The cuDNN backend runs closed-source cuDNN kernels, and the math
  fallback runs its matrix products on closed-source cuBLAS (both in the table above).

No CUDA kernel source is vendored in this repository.

## Regenerating this list

Reads the licence each installed package declares:

```bash
uv run python - <<'PY'
import re
from importlib.metadata import distributions
for dist in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = dist.metadata["Name"]
    if re.match(r"nvidia-|cuda-|triton", name, re.IGNORECASE):
        lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "none declared"
        print(name, dist.version, "|", lic.splitlines()[0])
PY
```
