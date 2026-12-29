# <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/check-dark.svg"><img src="assets/icons/check-light.svg" width="22" height="22" alt=""></picture> Platform & Hardware Compatibility

[← Back to README](../README.md) · [Quick Start Manual](quickstart.html) · [MCP Settings](mcp_settings.md) · [Optional VR Front End (`opt_vr`)](../opt_vr/README.md)

*Compatibility snapshot: December 2026.* Compatibility is the intersection of the hardware detector (`src/Detect_GPU.py`, revision `7`), the pinned Python 3.13 dependency stack (`src/Install_Dependencies.py`, state schema `6`), the operating system, and the installed GPU driver. A device can be eligible for an installation attempt without being guaranteed to work; the installer marks a device as validated only after a real tensor calculation succeeds on that device.

| Status | Meaning |
| --- | --- |
| **Tested** | The application has been run on that operating-system family. |
| **Supported** | The current installer and pinned upstream binary matrix cover the configuration. |
| **Provisional** | The detector can attempt it, but the configuration has not been project-tested or sits outside a fully validated upstream combination. |
| **Unsupported** | The current managed Python 3.13 dependency set cannot be installed or the application deliberately excludes the configuration. |

## Contents

- [Operating System & Architecture Matrix](#operating-system--architecture-matrix)
- [GPU Accelerator Support](#gpu-accelerator-support)
  - [NVIDIA CUDA](#nvidia-cuda)
  - [AMD ROCm](#amd-rocm)
  - [Intel XPU](#intel-xpu)
  - [Apple Silicon (MPS)](#apple-silicon-mps)
  - [CPU-Only & Numba JIT](#cpu-only--numba-jit)
- [Managed Python Stack & External Binaries](#managed-python-stack--external-binaries)
- [Startup, Console, Logs, Fonts & Desktop Integration](#startup-console-logs-fonts--desktop-integration)
- [Platform Troubleshooting](#platform-troubleshooting)

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/layout-grid-dark.svg"><img src="assets/icons/layout-grid-light.svg" width="18" height="18" alt=""></picture> Operating System & Architecture Matrix

Before installing any Python packages, `src/Install_Dependencies.py` (`unsupported_host_reason`) verifies the host architecture and operating-system floor so unsupported hosts fail immediately with an actionable message rather than partway through dependency resolution:

- **64-bit Python required** (`sys.maxsize > 2**32`; no 32-bit wheels exist for the pinned stack).
- **Windows:** `amd64` / `x86_64`, Windows 10 version 1809 (build `17763`) or newer.
- **Linux:** `x86_64` / `amd64`, `glibc >= 2.34` (satisfied by Ubuntu 22.04+ and Debian 12+).
- **macOS:** Apple Silicon (`arm64`), macOS 14.0 or newer.

The OS floor follows the pinned [Qt 6.11 supported-platform matrix](https://doc.qt.io/qt-6.11/supported-platforms.html) and the [PyTorch 2.14 wheel matrix](https://download.pytorch.org/whl/cpu/torch/).

| Platform | Architecture | Status | Requirements & Limits |
| --- | --- | --- | --- |
| **Windows 10 / 11** | `x86_64` (`amd64`) | **Supported** | **Windows 11 recommended.** CPU requires Windows 10 1809 (build `17763+`). NVIDIA CUDA drivers support Windows 10 22H2+ and Windows 11. Intel XPU requires Windows 11 (`build >= 22000`). Native AMD ROCm requires **Windows 11 25H2 build `26200+`**, the only Windows build covered by the ROCm 10.1 profile. |
| **Windows** | `x86` (32-bit) | **Unsupported** | Pinned binary dependencies do not publish Win32 wheels; rejected by the 64-bit host check. |
| **Windows** | `ARM64` | **Unsupported** | Blocked by multiple native gaps across the pinned stack (see details below). Explicitly rejected by `Install_Dependencies.py`, which enforces `amd64`/`x86_64` on `win32`. |
| **Ubuntu / Debian Linux** | `x86_64` | **Tested** | Requires `glibc >= 2.34` (Ubuntu 22.04+, Debian 12+). `install.sh` and the desktop launchers automatically inspect and offer to install missing Qt/XCB/QtWebEngine `apt` packages (handling Ubuntu 24.04+ / Debian 13+ `t64` renames). |
| **Other glibc Linux distributions** | `x86_64` | **Provisional** | Modern `glibc >= 2.34` distributions (Fedora, RHEL, Rocky, Oracle Linux, SLES, Arch) may work after installing equivalent Qt/XCB/QtWebEngine system libraries manually. Not project-tested; accelerator support follows the narrower vendor tables below. `musl`-based distributions (such as Alpine) are unsupported. |
| **Linux** | `ARM64` (`aarch64`) / other | **Unsupported** | The full pinned Python 3.13 stack and NCBI BLAST+ download (`linux-x86_64`) are neither resolved nor tested on Linux ARM64; rejected by `Install_Dependencies.py`. |
| **macOS** | Apple Silicon (`arm64`) | **Supported** | Requires **macOS 14.0 or newer**, using Apple MPS or CPU. Note that the Finder `.app` splash-screen launcher path in `install.sh` is implemented but has not yet been live-tested on macOS hardware. |
| **macOS** | Intel (`x86_64`) | **Unsupported** | PyTorch `2.14.0` does not publish the required Intel macOS runtime, and the managed BLAST+ pin (`macos-arm64`) is Apple Silicon only. |

> [!IMPORTANT]
> **Why Windows ARM64 is unsupported (native blockers):**
> 1. **2D OpenGL canvas (`vispy==0.17.0` + `freetype-py==2.5.1`):** Neither package publishes native `win_arm64` wheels.
> 2. **Embedded documentation viewer (`PySide6` `QtWebEngine`):** `PySide6` omits `QtWebEngine` on `win_arm64` (shipping only an empty ~0.1 MB stub even through `6.12.1`), breaking the help panel in `EMAPSSN_Tools.py`.
> 3. **ESM & scientific runtime wheels:** Core ESM runtime dependencies (`rdkit==2026.9.1`, `biotite==1.7.1`, `biotraj`, `zstd==1.5.7.2`) do not publish `win_arm64` wheels; additionally, on Python 3.13, `biopython==1.88` has no `win_arm64` wheel, `numba==0.67.0` publishes one only for Python 3.14, and the PyTorch index omits a `win_arm64` wheel for `MarkupSafe`.
> 4. **NCBI BLAST+ (`2.17.0`):** NCBI ships x64-only Windows binaries (`ncbi-blast-2.17.0+-x64-win64.tar.gz`).
> 5. **No GPU compute backends:** NVIDIA CUDA, AMD ROCm, and Intel XPU wheels are x64-only on Windows, leaving only CPU compute.
> 6. **Host guard:** `src/Install_Dependencies.py` enforces `amd64`/`x86_64` on `win32`. Running the x64 environment under Windows 11 **Prism** x64 emulation is not project-supported.

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/eye-dark.svg"><img src="assets/icons/eye-light.svg" width="15" height="15" alt=""></picture> Optional VR Front End (`opt_vr`)

The optional 3D VR viewer (`opt_vr` git submodule) has a separate hardware contract from the cross-platform 2D desktop suite because the **Godot 4.7.2** Vulkan/OpenXR client — not Python — renders to the headset. See [`opt_vr/README.md`](../opt_vr/README.md) for installation and protocol details.

| Requirement | Support / Details |
| --- | --- |
| **Operating System** | **Windows x64 only.** Every VR entry point refuses to start on Linux or macOS; Linux and macOS users should clone EMAP-SSN without `--recurse-submodules`. |
| **VR Client** | **Godot 4.7.2** Vulkan/OpenXR Windows client, downloaded and SHA-256-verified from `opt_vr/player_release.json` by `opt_vr\install_vr.bat` (communicates with `EMAPSSN_Viewer_VR.py` over Protocol v2 / v1 on `127.0.0.1:5005`). |
| **OpenXR Runtime** | Requires an active OpenXR runtime registered at `HKLM\SOFTWARE\Khronos\OpenXR\1\ActiveRuntime` (e.g., SteamVR, Oculus/Meta, Windows Mixed Reality, or Varjo). |
| **NVIDIA GPUs** | **Supported.** |
| **AMD GPUs** | **Supported** (SteamVR floor roughly RX 480). Expected to work with the vendor-neutral Vulkan/OpenXR Godot client, though not yet verified on AMD hardware. |
| **Intel Arc (A- and B-series)** | **Not supported for VR.** Even though Intel Arc is a supported XPU compute target in the main program, SteamVR refuses to start on Arc GPUs. |
| **Intel Integrated (UHD / Iris)** | **Not supported for VR.** |

`opt_vr/src/Detect_GPU_VR.py` performs a fast (~0.7 s) display-adapter and OpenXR registry preflight on every VR Configuration launch (exit codes: `0` ready, `10` unsupported GPU, `11` no OpenXR runtime, `12` unknown). Because VR Configuration remains useful without a headset attached, an unsupported verdict prints a warning rather than blocking startup.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/zap-dark.svg"><img src="assets/icons/zap-light.svg" width="18" height="18" alt=""></picture> GPU Accelerator Support

### Platform × Accelerator Matrix

| Accelerator | Windows x64 | Linux x86_64 | macOS ARM64 |
| --- | --- | --- | --- |
| **CPU** | Supported (Windows 10 1809+ / Windows 11) | Supported (Ubuntu 22.04+, Debian 12+; other glibc ≥ 2.34 distros provisional) | Supported (macOS 14.0+) |
| **NVIDIA CUDA** | CUDA 13.2 or CUDA 12.6 (NVIDIA drivers support Windows 10 22H2+ and Windows 11) | CUDA 13.2 or CUDA 12.6 (distro and driver must support the selected runtime) | Not supported |
| **AMD ROCm** | ROCm 10.1 on **Windows 11 25H2 build `26200+` only** | ROCm 10.1 on Ubuntu 22.04 / 24.04 / 25.10 / 26.04 and Ubuntu derivatives; Instinct MI300/MI350 also on AMD-listed RHEL, Rocky, Oracle Linux, Debian, and SLES releases | Not supported |
| **Intel XPU** | Windows 11 only (for PCI device IDs below) | Supported only for the device/OS combinations below | Not supported |
| **Apple MPS** | Not applicable | Not applicable | Supported on Apple Silicon with macOS 14.0+ |

### Candidate Selection & Multi-GPU Rules

`src/Detect_GPU.py` constructs an ordered candidate ladder ending in `cpu`, and `src/Install_Dependencies.py` installs and validates the first working backend:

- **Ranking order:** Compatible discrete GPUs outrank integrated GPUs (`discrete > unknown > integrated`); within the same device class, vendors rank `NVIDIA > AMD > INTEL > APPLE > CPU`.
- **Single backend per `.venv`:** One PyTorch wheel variant is installed per virtual environment; GPUs from different vendors cannot be active simultaneously inside the same `.venv`.
- **Multi-GPU visibility:** Multiple validated NVIDIA or Intel devices remain available to EMAP-SSN's automatic workload benchmarks. On mixed AMD discrete + integrated systems, only the preferred device class and GFX target is installed.
- **Automatic fallback:** If a backend fails installation or runtime tensor validation (`(torch.ones(1, device=...) + 1).item() == 2`), setup advances to the next candidate on the ladder (ultimately CPU), prints the exact failure reason, and prints the `--refresh-backend` command to retry after fixing the driver or download issue.
- **Shared HPC `.venv` preservation:** When a GPU-configured `.venv` is inspected on a CPU-only login node, setup preserves the installed accelerator wheel (verifying package metadata without requiring a visible GPU) and resumes live runtime tensor validation on GPU compute nodes.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/zap-dark.svg"><img src="assets/icons/zap-light.svg" width="15" height="15" alt=""></picture> NVIDIA CUDA

EMAP-SSN pins `torch==2.14.0` from either the `cu132` (`https://download.pytorch.org/whl/cu132`) or `cu126` (`https://download.pytorch.org/whl/cu126`) PyTorch wheel index. PyTorch 2.14 is the final PyTorch release shipping CUDA 12.6 builds.

| Installer Profile | Eligibility Rule | Driver Minimum | Compute Capability Range |
| --- | --- | --- | --- |
| **CUDA 13.2 (`cuda132`)** | **Every** selected NVIDIA GPU reports compute capability `>= 7.5` **and** driver version `>= 580`. | **≥ 580** (Windows & Linux) | `sm_75` through Blackwell (`sm_100` / `sm_120+`). Required for architectures newer than Hopper (`> 9.0`). |
| **CUDA 12.6 (`cuda126`)** | Used whenever CUDA 13.2 eligibility is not met. | **≥ 528.33** (Windows)<br>**≥ 525.60.13** (Linux) | `sm_50` – `sm_90` (Maxwell through Hopper). GPUs `< 5.0` are excluded with a warning and fall back to CPU. |

#### Compute Capability (`sm_xx`) Summary

| Architecture Generation | Compute Capability | Eligible Profile(s) | Notes |
| --- | --- | --- | --- |
| **Pre-Maxwell (Kepler and older)** | `< 5.0` | None (CPU fallback) | Excluded before download with a warning. |
| **Maxwell** | `5.0`, `5.2` | `cuda126` only | Requires driver ≥ 528.33 (Win) / ≥ 525.60.13 (Linux). |
| **Pascal** | `6.0`, `6.1` | `cuda126` only | Requires driver ≥ 528.33 (Win) / ≥ 525.60.13 (Linux). |
| **Volta** | `7.0` | `cuda126` only | Requires driver ≥ 528.33 (Win) / ≥ 525.60.13 (Linux). |
| **Turing** | `7.5` | `cuda132` (driver ≥ 580) or `cuda126` | Minimum architecture for CUDA 13.2. |
| **Ampere / Ada Lovelace** | `8.0`, `8.6`, `8.9` | `cuda132` (driver ≥ 580) or `cuda126` | Fully supported across both profiles. |
| **Hopper** | `9.0` | `cuda132` (driver ≥ 580) or `cuda126` | Upper ceiling of the CUDA 12.6 kernel set. |
| **Blackwell and newer** | `> 9.0` (`10.x`, `12.x`) | **`cuda132` only** | Requires driver ≥ 580. With driver `< 580`, excluded with a warning until the driver is updated. |

> [!WARNING]
> **Mixed-generation NVIDIA systems:** One CUDA wheel serves every NVIDIA GPU in the host. If a Blackwell (`> 9.0`) GPU sits alongside a pre-Turing (`< 7.5`) GPU, setup installs `cuda126` for the older card and excludes the newer card with a warning because `cuda126` carries no kernels above `9.0`.

References: [PyTorch 2.14 Release Matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) · [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda/gpus) · [Legacy GPUs](https://developer.nvidia.com/cuda/gpus/legacy) · [CUDA 12.6 Release Notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)

#### Runtime-Compiled CUDA / HIP Kernels (NVRTC & hiprtc)

EMAP-SSN ships **ten** zero-header, zero-toolkit GPU kernels (five for SSN layout physics and five for residue-embedding alignment, SSEARCH, and domain cropping), compiled on demand at runtime using the compiler library bundled inside the PyTorch wheel — no separate CUDA Toolkit or ROCm SDK installation is required:

- **NVIDIA CUDA:** Loads PyTorch's bundled NVRTC (`nvrtc64_<major>0_0.dll` / `nvrtc64_*.dll` on Windows; `libnvrtc.so.<major>` / `libnvrtc.so` on Linux) and the CUDA driver API (`nvcuda.dll` / `libcuda.so.1`), compiling with `--gpu-architecture=sm_XY --fmad=false`.
- **AMD ROCm:** Loads `hiprtc` (`rocm_sdk` / `hiprtc*.dll` / `libhiprtc.so`) and the HIP runtime (`amdhip64*.dll` / `libamdhip64.so`), compiling with `--offload-arch=<gcnArchName> -ffp-contract=off`.

| Module | Kernel (`extern "C" __global__`) | Purpose |
| --- | --- | --- |
| `src/utilities/Layout_GPU_Kernels.py` | `ssn_gather_tile_boxes` | Gathers active component coordinates into contiguous tiles and computes 128-node axis-aligned tile bounding boxes in shared memory. |
| `src/utilities/Layout_GPU_Kernels.py` | `ssn_repulsion` | Register-tiled all-pairs same-component Coulomb repulsion with tile-box cutoff skipping, pair/node force caps, outer-fifth cutoff taper, and deterministic `j_split` partial accumulation. |
| `src/utilities/Layout_GPU_Kernels.py` | `ssn_springs` | Zero-rest-length symmetric CSR spring force summation with optional ranked edge-limit cutoff (atomic-free). |
| `src/utilities/Layout_GPU_Kernels.py` | `ssn_springs_integrate` | Fused partial-repulsion reduction, total-repulsion cap, CSR springs, damped semi-implicit Euler integration, boundary bounce, and per-block squared-displacement reduction. |
| `src/utilities/Layout_GPU_Kernels.py` | `ssn_finish_rmsd` | Single-block deterministic RMSD reduction allowing up to 64 batched steps with zero host synchronization. |
| `src/utilities/Align_GPU_Kernels.py` | `align_exp_stats` | In-place cosine-to-similarity transform `exp(-(1 - clamp(cos, -1, 1)))` and exact two-pass row/column population mean and `0.5 / (std + 1e-8)` with non-finite detection. |
| `src/utilities/Align_GPU_Kernels.py` | `align_dp_f32_k4` | Division-free register-tiled 4-columns/thread warp-cooperative wavefront DP (128-column swaths) for exact float32 global (Needleman–Wunsch) + local (Smith–Waterman) alignment. |
| `src/utilities/Align_GPU_Kernels.py` | `align_dp_f64gap_k4` | Float64-gap exact twin for arbitrary gap penalties or scores exceeding `float32_exact_local_bound`. |
| `src/utilities/Align_GPU_Kernels.py` | `search_dp_k4` | Fixed-query Embedding SSEARCH DP (global or local) tracking bit-packed `(length:19 \| aligned:15 \| similar:15 \| identity:15)` in `uint64`. |
| `src/utilities/Align_GPU_Kernels.py` | `crop_dp_k4` | Fixed-query local domain-cropping DP (`Embedding_Cropping.py` `domain_template` mode) tracking packed `(path_len:22 \| ref_start:21 \| tgt_start:21)` and optimal end coordinates. |

**Validation, binary caching, and environment overrides:**

- **Startup self-check:** Before first use on a device in each process, layout kernels are validated against a float64 PyTorch reference (`tolerance = 2e-5`) and alignment kernels against CPU reference kernels (`tolerance = 1e-4` per residue). If compilation, loading, or numerical agreement fails, EMAP-SSN automatically falls back to bounded-memory PyTorch / CPU paths and logs why.
- **Per-user binary cache (`src/utilities/GPU_Kernel_Cache.py`):** Validated binaries are cached under `%LOCALAPPDATA%\EMAP-SSN\gpu_kernels` (Windows), `$XDG_CACHE_HOME/emap-ssn/gpu_kernels` or `~/.cache/emap-ssn/gpu_kernels` (Linux), or `~/Library/Caches/EMAP-SSN/gpu_kernels` (macOS), keyed by kernel source hash, compiler version, and GPU architecture.
- **Environment controls:**
  - `SSN_LAYOUT_GPU_KERNELS=0` — force the PyTorch row-block layout fallback.
  - `SSN_ALIGN_GPU_KERNELS=0` — force the PyTorch + CPU dynamic-programming alignment fallback.
  - `SSN_LAYOUT_GPU_KERNEL_CACHE=<path|0>` — redirect the shared kernel cache or disable disk caching (`0`/`off`/`false`/`no`).
- **PyTorch 2.14 Linux native JIT guard (`src/utilities/Torch_Environment.py`):** EMAP-SSN sets `TORCH_DISABLE_NATIVE_JIT=1` before importing `torch` so batched outer products (such as ESM-2 rotary position embeddings) use PyTorch's built-in kernels rather than invoking Triton's C compiler on Linux desktops without `gcc`/`clang`.

#### GPU OOM Auto-Restart Supervisor (`src/utilities/Tool_Supervisor.py`)

A GPU out-of-memory error can leave a CUDA context in a "sticky" unrecoverable state, causing PyTorch's C++ teardown to abort the process (`0xC0000409` / NTSTATUS `>= 0xC0000000` or exit `3` on Windows; `SIGABRT`/`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE` on POSIX). Heavy GPU pipeline scripts (`Generate_Embeddings.py`, `Align_Similarity_Matrix.py`, `Embedding_SSEARCH.py`, `Embedding_MSA.py`, `Embedding_Cropping.py`, `Network_Injection.py`) run under a lightweight stdlib-only parent supervisor:

- If the child recorded a GPU OOM note (`record_note`) and then exited abnormally, the supervisor waits up to 60 seconds for GPU memory to clear and automatically restarts the run **at most once** with a reduced planning memory budget (`RESTART_MEMORY_FRACTION = 0.5`).
- Normal exits, ordinary errors, Ctrl+C, explicit kills, and crashes without an OOM note are passed through untouched.
- Set `SSN_TOOL_SUPERVISOR=0` to disable supervision and run in a single process.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/zap-dark.svg"><img src="assets/icons/zap-light.svg" width="15" height="15" alt=""></picture> AMD ROCm

Windows and Linux share a single ROCm 10.1 PyTorch profile: `torch[device-<gfx>]==2.14.0+rocm10.1.0` from `https://stable.repo.amd.com/rocm/whl-next/`, where `<gfx>` selects the matching `amd-torch-device-*` kernel package for the detected GPU.

> [!IMPORTANT]
> **Windows ROCm requires Windows 11 25H2 build `26200` or newer.** Windows 11 builds below `26200` are not eligible for native ROCm and fall back to the next eligible accelerator or CPU.

#### Eligible AMD GFX Architecture × OS Matrix

| GFX Target | Architecture / Representative Hardware | Device Class | Windows 11 25H2 (`26200+`) | Linux OS Releases |
| --- | --- | --- | --- | --- |
| `gfx1201` | RDNA 4 — Radeon RX 9070 / XT / GRE, AI PRO R9700 / R9700S, R9600D | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1200` | RDNA 4 — Radeon RX 9060 / XT / XT LP | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1100` | RDNA 3 — Radeon RX 7900 XTX / XT / GRE, PRO W7900, W7800 | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1101` | RDNA 3 — Radeon RX 7800 XT, RX 7700 / XT, PRO W7700, V710 | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1102` | RDNA 3 — Radeon RX 7600 / XT / S / M / M XT, RX 7650 GRE, RX 7700S, PRO W7600 / W7500 | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1103` | RDNA 3 APU — Radeon 740M / 760M / 780M | Integrated | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1150` | RDNA 3.5 APU — Radeon 880M / 890M (Ryzen AI 9 HX 370 / 375) | Integrated | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1151` | RDNA 3.5 APU — Radeon 8050S / 8060S (Ryzen AI Max) | Integrated | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1152` | RDNA 3.5 APU — Radeon 820M / 840M / 860M (Ryzen AI 5/7 340 / 345 / 350 / PRO 340 / 440) | Integrated | Eligible (name / CPU match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1153` | RDNA 3.5 APU — Radeon 840M on Ryzen AI 5 430 / 435 / PRO 435 & AI 7 445 | Integrated | Eligible (CPU-disambiguated) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1030` | RDNA 2 — Radeon PRO W6800, V620 | Discrete | Eligible (name match) | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1031`–`gfx1036` | RDNA 2 — additional channel-supported GPUs | Discrete / iGPU | Not eligible on Windows | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx1010`–`gfx1012` | RDNA 1 — channel-supported GPUs | Discrete | Not eligible on Windows | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx908`, `gfx90a` | Instinct CDNA / CDNA 2 | Discrete | Not eligible on Windows | Ubuntu 22.04, 24.04, 25.10, 26.04 + derivatives |
| `gfx942` | Instinct CDNA 3 (MI300A, MI300X, MI325X) | Discrete | Not eligible on Windows | Ubuntu 22.04 / 24.04 / 25.10 / 26.04 + derivatives; RHEL 8.10, 9.4, 9.6, 9.8, 10.0, 10.2; Rocky Linux 9; Oracle Linux 8, 9, 10; Debian 12, 13; SLES 15.7, 16.0 *(non-Ubuntu provisional)* |
| `gfx950` | Instinct CDNA 4 (MI350X, MI355X) | Discrete | Not eligible on Windows | Ubuntu 22.04 / 24.04 / 25.10 / 26.04 + derivatives; RHEL 8.10, 9.4, 9.6, 9.8, 10.0, 10.2; Oracle Linux 9, 10; Debian 12, 13; SLES 15.7, 16.0 *(non-Ubuntu provisional)* |

*Notes:*
- `gfx1250` is intentionally omitted while designated a technology preview by AMD in PyTorch 2.14.
- **How GFX targets are identified:** Windows exposes no direct GFX query, so `Detect_GPU.py` matches adapter names (and CPU model names for generic/shared APU names such as `Radeon 840M`) against its pinned snapshot (`AMD_GFX_PATTERNS`). On Linux, `amdgpu`'s kernel KFD topology (`/sys/class/kfd/kfd/topology/nodes/*/properties`) reports each GPU's exact `gfx_target_version` by PCI address without any ROCm userspace installed; when KFD nodes are absent, a single unambiguous target from `rocm_agent_enumerator -name` or `rocminfo` is accepted. A Linux GPU with no matching KFD node cannot run ROCm, and a name-only Linux match without KFD/ROCm confirmation is treated as `provisional`.
- **Ubuntu derivatives:** Distributions carrying `ID_LIKE=ubuntu` and a matching `UBUNTU_CODENAME` (`jammy`, `noble`, `questing`, `resolute` — e.g., Linux Mint, Pop!_OS) are recognized alongside Ubuntu itself. (AMD's upstream ROCm 10.1.0 matrix lists Ubuntu 22.04, 24.04, and 26.04 — and 24.04/26.04 for Ryzen iGPUs; Ubuntu 25.10 and derivatives are accepted provisionally and decided by runtime tensor validation.)
- **Linux kernel driver & permissions:** The installer does **not** install the Linux kernel driver or system ROCm stack. `/dev/kfd` must exist and be readable and writable by the current user (typically via `render` and `video` group membership). Consult AMD's [ROCm 10.1.0 Compatibility Matrix](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html) for driver requirements.
- **Runtime-compiled HIP/RTC kernels:** Both `Layout_GPU_Kernels.py` and `Align_GPU_Kernels.py` include hiprtc compilation paths (using portable 32-lane shared-memory reductions for wave32 and wave64 GPUs), but **the ROCm kernel builds have not been tested on AMD hardware**. The startup reference self-check automatically falls back to PyTorch if compilation or numerical accuracy fails; `SSN_LAYOUT_GPU_KERNELS=0` and `SSN_ALIGN_GPU_KERNELS=0` force the fallback explicitly.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/zap-dark.svg"><img src="assets/icons/zap-light.svg" width="15" height="15" alt=""></picture> Intel XPU

EMAP-SSN pins `torch==2.14.0` from `https://download.pytorch.org/whl/xpu`. Eligibility follows the exact GPUs for which the PyTorch 2.14.0 XPU wheels ship ahead-of-time compiled kernels (`torch-xpu-ops`), matched by **PCI device ID (`8086:xxxx`)** rather than marketing names (since Intel brands the same silicon differently depending on memory configuration).

| Device Family | Class | PCI Device IDs (`8086:`) | Supported OS Combinations |
| --- | --- | --- | --- |
| **Arc A-series (Alchemist)**, incl. Arc Pro | Discrete | `5690–5697`, `56A0–56A6`, `56B0–56B3`, `56BA–56BF` | Windows 11; Ubuntu 24.04, 25.10, 26.04 |
| **Arc B-series (Battlemage)**, incl. Arc Pro | Discrete | `E202`, `E209`, `E20B–E20D`, `E210–E212`, `E215`, `E216`, `E220–E223` | Windows 11; Ubuntu 24.04, 25.10, 26.04 |
| **Core Ultra Series 1 H** (Meteor Lake-H) | Integrated | `7D55`, `7DD5` | Windows 11; Ubuntu 24.04, 25.10, 26.04 |
| **Core Ultra Series 1 U** (Meteor Lake-U) | Integrated | `7D40`, `7D45` | **Windows 11 only** *(Linux wheel omits `mtl`)* |
| **Core Ultra Series 2 H** (Arrow Lake-H) | Integrated | `7D51`, `7DD1` | Windows 11; Ubuntu 24.04, 25.10, 26.04 |
| **Core Ultra Series 2 V** (Lunar Lake) | Integrated | `6420`, `64A0`, `64B0` | Windows 11; Ubuntu 24.04, 25.10, 26.04 |
| **Core Ultra Series 3** (Panther Lake) | Integrated | `B080–B087`, `B08F`, `B090`, `B0A0`, `B0B0` | Windows 11; Ubuntu 25.10 or 26.04 *(needs Linux 6.17 `xe` driver)* |
| **Data Center GPU Max** (1100, 1100C, 1350, 1450, 1550) | Discrete | `0B69`, `0B6E`, `0BD5–0BDB` | **Linux only:** Ubuntu 22.04, RHEL 9.2, SLES 15 *(non-Ubuntu provisional)* |
| **Other Intel graphics** (Arrow Lake-U / -S, Wildcat Lake, Data Center GPU Flex, Max 1550VG, Iris Xe, UHD, HD) | — | *(unlisted)* | **Not eligible** — falls back to another accelerator or CPU |

*Notes:*
- Only when no PCI device ID can be queried does `Detect_GPU.py` fall back to name matching for Arc, Core Ultra Arc, or Data Center GPU Max.
- **Driver requirement:** Intel's graphics/compute driver must be installed. On Windows, an adapter reported as `Microsoft Basic Display Adapter` has no Intel driver and is rejected. See the [PyTorch 2.14 Intel XPU Guide](https://docs.pytorch.org/docs/2.14/notes/get_start_xpu.html).
- **Integrated XPU benchmarking:** Validated integrated Intel XPU GPUs are not excluded by assumption; they compete against CPU in automatic workload benchmarks.
- **Runtime behavior:** On XPU, SSN physics uses the deterministic bounded-memory PyTorch `TorchRepulsion` / `TorchSprings` path (`Layout_GPU_Kernels` custom NVRTC/hiprtc kernels are CUDA/ROCm-only). If XPU installation or tensor validation fails, setup falls back cleanly to CPU.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/zap-dark.svg"><img src="assets/icons/zap-light.svg" width="15" height="15" alt=""></picture> Apple Silicon (MPS)

Apple Metal Performance Shaders (`mps`) is selected only when **both** `darwin` and `arm64` are detected on macOS 14.0+, using the standard PyTorch `2.14.0` build after runtime tensor validation. See [Apple's PyTorch Metal requirements](https://developer.apple.com/metal/pytorch/).

| Pipeline Stage / Subsystem | Apple Silicon Execution Path |
| --- | --- |
| **Protein Language Model Embeddings (`Generate_Embeddings.py`)** | **MPS-accelerated** (selectable via `auto` or `mps`, with CPU fallback). |
| **Local 3D Structure Prediction (`Predict_Structures.py`, Viewer `esmfold`)** | **MPS-accelerated** for local ESM3 open model (`biohub/esm3-sm-open-v1`); remote Biohub ESMFold 2 requires no local GPU. |
| **Pairwise Embedding Alignment (`Align_Similarity_Matrix.py`)** | **MPS-accelerated** (supports tiled execution and BF16 with unified-memory budgeting reserving `max(2 GiB, 20% of recommended_max_memory)` and single in-flight slot; DP uses Numba CPU kernels). |
| **Embedding SSEARCH, Cropping, MSA, Network Injection** | **MPS scalar GPU scoring** (tiled `Embedding_SSEARCH` is CUDA/ROCm-only; MPS runs single-lane scalar GPU scoring paired with Numba CPU DP). |
| **SSN Force-Directed Physics (`Layout_Engine_SSN.py`)** | **MPS (`SSNSimulationGPU` PyTorch row-block path) or Numba CPU (`SSNSimulationCPU`)** — `auto` benchmarks both and picks the faster backend (custom NVRTC/hiprtc kernels are CUDA/ROCm-only). |
| **UMAP & PaCMAP Layouts** | **CPU / Numba only** (`umap-learn` and the deterministic Numba PaCMAP optimizer do not use MPS). |
| **BLASTP (`Align_Substitution_Matrix.py`)** | **CPU only** using native `macos-arm64` NCBI BLAST+ `2.17.0` binaries. |

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/sliders-horizontal-dark.svg"><img src="assets/icons/sliders-horizontal-light.svg" width="15" height="15" alt=""></picture> CPU-Only & Numba JIT

When no eligible GPU passes validation (or on CPU-only machines), EMAP-SSN installs `torch==2.14.0` from `https://download.pytorch.org/whl/cpu` and executes heavy numerical kernels on multi-threaded Numba JIT (`numba==0.67.0`).

- **Disk-cached Numba kernels:** CPU physics (`src/utilities/Layout_CPU_Kernels.py`), pairwise DP (`src/utilities/Network_Kernels.py`), guide-tree MSA (`src/utilities/MSA_Kernels.py`), and deterministic PaCMAP (`src/utilities/PaCMAP_Pairs.py`) compile with `@jit(nopython=True, nogil=True, parallel=True, cache=True)` so repeated launches avoid multi-second LLVM recompilation.
- **Automatic thread budget (`src/utilities/Numba_Threads.py`):** By default, parallel Numba kernels reserve `RESERVED_CPUS = 2` logical CPUs (`max(1, usable_cpus - 2)`), keeping the desktop/Viewer responsive and avoiding thread-straggler slowdowns observed when saturating 100% of logical cores. Set `NUMBA_NUM_THREADS=<N>` before launch to override the thread count explicitly.
- **Memory & runtime expectations:** The bundled 860-sequence benchmark (`ESM-2 8M`, 11 stages) takes ~6 minutes on an RTX 5070 Ti + Core Ultra 7 265KF and significantly longer without a GPU. Running large pLMs (ProtT5, ProstT5, Ankh3, ESM-C 600M, local ESM3) on CPU is functional but substantially slower and requires ample system RAM (16–32 GB+ recommended for medium/large sequence sets).

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/layers-dark.svg"><img src="assets/icons/layers-light.svg" width="18" height="18" alt=""></picture> Managed Python Stack & External Binaries

Launchers manage an isolated Python 3.13 virtual environment (`.venv`) using `uv`. Dependencies are installed in a strict five-step sequence inside `src/Install_Dependencies.py` so transitive `torch` requirements (such as `accelerate`) never overwrite the selected hardware wheel and `esm`'s narrow upstream pins (`torch<2.12.0`, `transformers<5.0.0`) never downgrade the runtime:

1. `src/requirements.txt` (core desktop, scientific, visualization, and MCP packages — no `torch`, `transformers`, or `esm`)
2. `torch==2.14.0` (or `torch[device-<gfx>]==2.14.0+rocm10.1.0`) from the chosen accelerator index
3. `transformers==5.17.0` (pulls `tokenizers`, `safetensors`, `huggingface_hub` without altering `torch`)
4. `src/esm_runtime_requirements.txt` (23 pinned ESM runtime dependencies; deliberately omits Linux CUDA-13-only `cuequivariance-torch` and `cuequivariance-ops-torch-cu13`, which are only imported behind a `try/except` in ESMFold2)
5. `esm==3.4.1.post1` with `--no-deps`

### Pinned Core Versions

| Category | Package / Tool | Pinned Version | Role & Notes |
| --- | --- | --- | --- |
| **Runtime & Installer** | Python | `3.13` | Managed `.venv` interpreter. |
| | `uv` | latest installer | Bootstrapped to `~/.local/bin` with `UV_NO_MODIFY_PATH=1` if missing. |
| **Desktop GUI & Rendering** | `PySide6` | `6.11.2` | LGPL-3.0 dynamic Qt 6.11 bindings; `QtWebEngine` used solely for the Tools documentation panel. |
| | `vispy` | `0.17.0` | Hardware-accelerated 2D OpenGL network canvas. |
| | `matplotlib` / `logomaker` | `3.11.2` / `0.8.7` | Sequence logos and scientific plotting. |
| | `markdown` | `3.11` | Tools help-page rendering. |
| **Scientific & Graph Compute** | `numpy` | `2.5.3` | Bounded by `numba==0.67.0` (`numpy<2.6`). |
| | `scipy` | `1.18.1` | Sparse matrices, statistics, clustering, and layout utilities. |
| | `scikit-learn` | `1.9.1` | Dimensionality reduction and ML utilities. |
| | `numba` | `0.67.0` | Disk-cached parallel CPU JIT kernels (`Layout_CPU_Kernels`, `Network_Kernels`, `MSA_Kernels`, `PaCMAP_Pairs`). |
| | `umap-learn` | `0.5.12` | UMAP manifold layout engine. |
| | `graspologic-native` | `1.3.1` | MIT-licensed Rust Leiden community detection engine. |
| | `networkx` / `markov-clustering` | `3.6.1` / `0.0.6.dev0` | Graph topology and MCL clustering. |
| | `pandas` / `openpyxl` / `xlrd` | `3.0.6` / `3.1.5` / `2.0.2` | Tabular metadata and `.xlsx`/`.xls` import/export. |
| | `threadpoolctl` | `3.7.0` | Deterministic single-thread BLAS control during prefilter calibration. |
| **Bioinformatics & Storage** | `biopython` | `1.88` | FASTA, alignment, and sequence utilities. |
| | `h5py` | `3.16.0` | HDF5 networks, embeddings, sparse MSAs, and v2 layout caches. |
| | `httpx` / `psutil` / `jsonschema` / `tqdm` | `0.28.1` / `7.2.2` / `4.26.0` / `4.70.1` | DB enrichment & Biohub HTTP, process tracking, strict JSON schemas, progress bars. |
| | `sentencepiece` / `protobuf` | `0.2.2` / `7.36.2` | Required by Transformers 5.x to convert `spiece.model` tokenizers (ProtT5, ProstT5). |
| **Deep Learning & pLMs** | `torch` | `2.14.0` (`+rocm10.1.0` on AMD) | Backend-specific build (`cu132`, `cu126`, `rocm10.1.0`, `xpu`, `mps`, or `cpu`). |
| | `transformers` | `5.17.0` | ESM-2, ProtBERT, ProtT5, ProstT5, Ankh, and Ankh3 adapters. |
| | `esm` | `3.4.1.post1` | ESMC embeddings and local ESM3 structure prediction (installed `--no-deps` with 23 pinned runtime deps including `accelerate==1.15.0`, `biotite==1.7.1`, `rdkit==2026.9.1`, `huggingface_hub==1.33.0`, `safetensors==0.8.0`, `zstd==1.5.7.2`). |
| **MCP Server** | `mcp` | `2.2.0` | Official Model Context Protocol SDK for `src/EMAPSSN_MCP_Server.py` (`0.17.0`). |

*Note:* Direct pins in `src/requirements.txt`, `src/esm_runtime_requirements.txt`, and `src/Install_Dependencies.py` are locked; transitive sub-dependencies resolve freely to compatible versions.

### External Binary: NCBI BLAST+ `2.17.0`

BLASTP workflows (`Align_Substitution_Matrix.py`) can use any installed `blastp`/`makeblastdb` on `PATH` or configured in **BLASTP Directory**, or install the pinned **NCBI BLAST+ `2.17.0`** directly from the Tools **Download** button (`src/utilities/BLAST_Download.py` & `src/resources/blast/blast_pin.json`):

| Platform Key | Upstream Archive | Archive / Installed Size | Extracted Files | Platform Prerequisites & Signing |
| --- | --- | --- | --- | --- |
| `windows-x86_64` | `ncbi-blast-2.17.0+-x64-win64.tar.gz` | 143.4 MB / 34.5 MB | `blastp.exe`, `makeblastdb.exe`, `nghttp2.dll` | Windows 10+ x64 + **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`). Unsigned. |
| `linux-x86_64` | `ncbi-blast-2.17.0+-x64-linux.tar.gz` | 296.0 MB / 62.6 MB | `blastp`, `makeblastdb` | `x86_64`, `glibc >= 2.28`, `libgomp.so.1` (`libgomp1` on Debian/Ubuntu, `libgomp` on Fedora/RHEL). Not compatible with `musl`/Alpine. |
| `macos-arm64` | `ncbi-blast-2.17.0+-aarch64-macosx.tar.gz` | 205.5 MB / 46.9 MB | `blastp`, `makeblastdb` | macOS 14.0+, `arm64` thin binary. Ad-hoc linker-signed (not notarized). |

Downloads stream over HTTPS with strict size and SHA-256 verification on both the archive and each extracted binary, execute `blastp -version` in a staging directory before atomically swapping into `<dest>/blast-2.17.0+`, and disable NCBI telemetry via `BLAST_USAGE_REPORT=false`.

### Runtime Validation & Environment State

| Component / File | Role & Behavior |
| --- | --- |
| `src/Detect_GPU.py` | Inventories GPUs and emits the ordered candidate ladder (`python src/Detect_GPU.py --json` prints the full diagnostic report). Its `hardware_compatibility_material` intentionally excludes PCI bus addresses, enumeration order, and within-profile driver bumps so harmless refreshes or equivalent HPC nodes reuse `.venv`. |
| `src/Install_Dependencies.py` | Manages `.venv` installation and read-only launch verification (`--check-only`, `--dry-run`, `--refresh-backend`). Run `python src/Install_Dependencies.py --refresh-backend` inside `.venv` to force re-evaluation of the entire accelerator ladder (on a CPU-only node, this explicitly selects CPU). |
| `uv pip check` | Verified on every install and launch (skipped only if `uv` is unavailable on `--check-only`). Fails closed unless every reported incompatibility matches the sanctioned `esm` deviations (`torch==2.14.0`, `transformers==5.17.0`, and omitted `cuequivariance-*`). |
| `.venv/ssn_backend.json` | Persists `STATE_SCHEMA = 6`, `COMPATIBILITY_REVISION`, hardware fingerprint, requirement hashes, active backend, and `validated_devices` (which `src/utilities/Hardware_Acceleration.py` reads so tools only expose validated runtime devices). |
| `.venv/ssn_esm_stack.json` | Caches a stat-only fingerprint of the interpreter, pins, smoke-test code, and `site-packages` `.dist-info/RECORD` files (`ESM_STACK_RECORD_SCHEMA = 1`) so the ~6–20 s ESM/Transformers import smoke test is skipped until packages change. Deleting this file re-runs the smoke test on the next launch. |
| `SSN_ALLOW_UNSUPPORTED_HOST=1` | Optional environment override that bypasses the pre-install OS/architecture refusal in `Install_Dependencies.py` for experimentation. Such hosts remain unsupported. |

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/square-terminal-dark.svg"><img src="assets/icons/square-terminal-light.svg" width="18" height="18" alt=""></picture> Startup, Console, Logs, Fonts & Desktop Integration

### Start-Up Screen & Zero-Console Launchers

Desktop shortcuts, Linux `.desktop` entries, and macOS `.app` bundles launch Configuration, Tools, VR Configuration, and Viewer sessions through `src/desktop/Desktop_Launcher.py` and `src/desktop/Desktop_Launcher_Monitor.py` without opening a terminal window:

- **Windows (`EMAP-SSN.exe`):** `install.bat` (and `opt_vr\install_vr.bat`) runs `src\bin\Build_Launcher.bat` to compile `src\bin\Launcher.cs` using the Windows inbox .NET Framework C# compiler (`csc.exe`, zero downloads) into a small AnyCPU GUI-subsystem stub (`EMAP-SSN.exe`). It clears conflicting inherited environment variables (`PYTHONHOME`, `PYTHONPATH`, `PYTHONSAFEPATH`, `QT_PLUGIN_PATH`, `QT_QPA_PLATFORM_PLUGIN_PATH`, `QML_IMPORT_PATH`, `QML2_IMPORT_PATH`) and starts the hidden Python launcher (`viewer`, `tools`, or `vr`). It falls back to a visible console (`EMAPSSN_Desktop_Launcher.bat`) automatically on first start (when `.venv` does not exist yet), on early launcher failure, or when `--console` is passed.
- **Start-up screen behavior:** Opens within ~0.3 s in the window's saved Studio accent color and tracks dependency checks, optional kind steps (such as **Checking VR hardware…** for `opt_vr`), PyTorch import, and GUI initialization.
  - **Show details** expands live colored stdout/stderr with **Copy** and **Open log**; if details are expanded when the window becomes ready, the screen stays open at **Ready** until **Close** is clicked, otherwise it closes automatically. On startup failure, it reopens with error details.
  - **−** minimizes while loading continues; **×** (or Alt+F4 / taskbar close on Windows) cancels an in-progress launch cleanly. Once the main window is ready, closing the start-up screen leaves the application running.
  - Behaves as a regular draggable window (not always-on-top) with its own taskbar/dock button.
- **Embedded live layout logs:** Generating a new layout from Configuration (or VR Configuration) streams progress, stages, steps, and RMSD directly into the bottom Tip Panel (`src/desktop/Layout_Run_Panel.py`) with **Stop**, **Copy**, and **Return** controls — no external terminal opens — and hands off straight to the Viewer.
- **MCP-launched Viewers:** `emapssn_viewer_control(action="start_session", mode="normal")` opens the Viewer via the same start-up screen without a terminal (failing immediately if no display is available).

### Single-Instance Handover

- **Configuration (`SSN_Config`), Tools (`SSN_Tools`), and VR Configuration** each bind a per-user, per-checkout `QLocalSocket` single-instance channel (`ssn-<id>-<hash>`) and launcher lock (`QLockFile`). Launching an already-open window brings it forward without showing a splash screen; because each kind has its own channel, Configuration, Tools, and VR Configuration can all remain open simultaneously.
- **Desktop Viewers (`session`)** allow multiple concurrent windows.
- **VR Viewer (`opt_vr`)** enforces one instance per Windows desktop session using a kernel-released named mutex (`src/Single_Instance_VR.py`) and `SO_EXCLUSIVEADDRUSE` on its TCP listener so two processes never contend for one headset.

### Console Window & Rotating Logs (`src/utilities/Console_Capture.py`)

Because desktop windows start without a terminal, `Console_Capture.py` redirects OS file descriptors `1` and `2` (capturing Python, Qt, Numba, CUDA libraries, `faulthandler`, and inherited child-process output):

- **Rotating log files:** Every run writes to `temp/logs/<app>-<time>-<pid>.log` (`config-`, `tools-`, `viewer-`, or `vr-config-`), rotating at **8 MB** (`LOG_BYTES = 8 * 1024 * 1024`) and keeping the **10 most recent** files per window (`LOG_KEEP = 10`). Set `SSN_LOG_DIR` to redirect logs to another directory.
- **Automatic secret redaction:** API keys and tokens (`sk-…`, `hf_…`, `AIza…`, `gh*_…`, `xox*`, `AKIA…`, `Bearer …`, `api_key=…`, `authorization: …`) are replaced with `<redacted>` before writing to either the ring buffer or log files.
- **Viewer Console window:** Keeps the last **20,000 lines** in memory for the Viewer's bottom-left **Console** button (with timestamps, search/filter, **Open log**, and quick-launch buttons for open browser pages: `meta`, `agent`, `esmfold`, `tree`, `dca`/`msa`). Configuration and Tools have no in-app Console window — inspect their output in `temp/logs/`.
- **Terminal / `--console` mode:** Pass `--console` (`EMAP-SSN.exe viewer --console`, `EMAP-SSN.exe vr --console`, or `src/bin/EMAPSSN_Desktop_Launcher.sh viewer --console`) or run the direct scripts (`src\bin\EMAPSSN.bat`, `src\bin\EMAPSSN_Tools.bat`, `./emapssn`, `./emapssn_tools`, `src/bin/EMAPSSN.sh`, `src/bin/EMAPSSN_Tools.sh`) from a terminal. When started with `--console`, the Viewer sends output to that terminal and keeps its Console window solely for the browser-page shortcut row.

### OS Desktop Integration Details

- **Windows:**
  - **Taskbar grouping (`src/desktop/Taskbar_Identity.py`):** Each window and its start-up screen share an explicit `AppUserModelID` (`ca.utoronto.emapssn.config.window`, `ca.utoronto.emapssn.tools.window`, `ca.utoronto.emapssn.viewer`) via `SetCurrentProcessExplicitAppUserModelID` and `SHGetPropertyStoreForWindow` so the splash button merges seamlessly into the window's own taskbar group with its small icon and clean relaunch pin.
  - **Smart App Control:** Must be set to **Off** on Windows 11 (see [Windows Troubleshooting](#windows)).
  - **Developer Mode:** Recommended so Hugging Face `transformers` model caches can create symlinks without elevation instead of duplicating model weights.
  - **Win32 Long Paths:** Recommended (`LongPathsEnabled = 1`) so deeply nested checkouts and long sequence-header PDB filenames do not exceed the 260-character Windows limit (external binaries like BLAST+ may still prefer short paths such as `C:\SSN\`).
- **macOS (`install.sh`):**
  - Generates `EMAP-SSN.app` and `EMAP-SSN Tools.app` in the project root with `LSUIElement = true` (so the wrapper bundle does not create a duplicate Dock icon), symlinks `.venv/bin/EMAP-SSN` and `.venv/bin/EMAP-SSN Tools` to `python` so the Dock and menu bar display the application name instead of `python`, appends `/opt/homebrew/bin:/usr/local/bin` to `PATH` for Finder-launched `uv` lookup, and opens Terminal via a `.command` document (Launch Services, requiring no Apple Events automation permission) only when first-time setup, repair, or fallback is required.
  - Keep the checkout outside iCloud-synced folders (`Desktop`, `Documents`, `Downloads`); see [macOS Troubleshooting](#macos).
- **Linux (`install.sh`):**
  - Creates `./emapssn`, `./emapssn_tools`, and `.desktop` entries (`emapssn.desktop`, `emapssn_tools.desktop`) running `src/bin/EMAPSSN_Desktop_Launcher.sh`. A terminal opens only when `.venv` is missing, environment setup/repair is needed, a system library is missing, or the start-up screen cannot start.
  - The start-up screen sets the same X11 `WM_CLASS` and Wayland `desktopFileName` as the main window so docks group them together. On X11, the start-up screen stays on top for its first 2.5 s so focus-stealing prevention does not hide it; on Wayland, the splash runs natively on Wayland (while the app windows move to XWayland) where the compositor controls placement and stacking.
  - If the application menu or Desktop contains `.desktop` files pointing to an older checkout, `install.sh` reports them; GNOME Shell may keep launching an already-cached menu entry from an old path until you log out and back in.

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/palette-dark.svg"><img src="assets/icons/palette-light.svg" width="15" height="15" alt=""></picture> Bundled Fonts & Additional Language Fonts

Qt registers bundled fonts privately at runtime without installing them into the operating system (`src/resources/fonts/desktop/README.md`):

- **Desktop Core (`4.68 MiB` / 4,908,576 bytes):** Eight hinted static TTFs from `noto-monthly-release-2026.05.01` (`NotoSans` and `NotoSansMono` in Regular, Medium, SemiBold, Bold) covering Latin, Greek, Cyrillic, IPA, combining marks, and scientific punctuation.
- **Simplified Chinese (`4.37 MiB` / 4,583,760 bytes):** `NotoSansSC-Regular.ttf` and `NotoSansSC-Bold.ttf`, subsetted to all 7,445 GB2312 characters (6,763 hanzi) plus ASCII, Latin-1, Latin Extended-A, and CJK/fullwidth punctuation. Registered **only** while Simplified Chinese (`zh_CN`) is active (for Qt widgets, VisPy canvas text, and browser pages via `'EMAP-SSN Language'`), so other languages preserve OS font fallback for shared CJK glyphs.
- **Adding other writing systems:** Download the matching family from [Noto Fonts](https://notofonts.github.io/) and install it into the OS, then restart EMAP-SSN:
  - **Windows:** Right-click the font file → **Install** or **Install for all users**.
  - **macOS:** Open in **Font Book** → **Install Font**.
  - **Linux:** Copy to `~/.local/share/fonts/`, run `fc-cache -f`, and restart.

> [!NOTE]
> Copying font files into `src/resources/fonts/desktop/` does **not** load them: Qt does not scan that directory, and EMAP-SSN registers only the files listed in its bundled `SHA256SUMS` manifest and language packs. OS-installed fonts supply fallback across PySide6/Qt widgets, whereas VisPy network canvas labels remain limited to the bundled faces (`Noto Sans`, plus `Noto Sans SC` when Simplified Chinese is active).

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/wrench-dark.svg"><img src="assets/icons/wrench-light.svg" width="18" height="18" alt=""></picture> Platform Troubleshooting

### Windows

- **Windows 11 Smart App Control blocks launch or `.pyd`/`.dll` imports:**
  Smart App Control blocks unsigned executables and native Python extensions (including the locally compiled `EMAP-SSN.exe` launcher and unsigned `.pyd`/`.dll` libraries inside `.venv`) and does not support per-folder exclusions. Open **Windows Security → App & browser control → Smart App Control settings** and set it to **Off**. *(Windows 11 25H2+ allows re-enabling it later without resetting Windows; earlier Windows 11 builds require a reset to re-enable.)*
- **NCBI BLAST+ fails to start (`vcruntime140.dll`, `vcruntime140_1.dll`, or `msvcp140.dll` missing):**
  Install the **Microsoft Visual C++ 2015–2022 Redistributable (x64)** from `https://aka.ms/vs/17/release/vc_redist.x64.exe` and retry.
- **CUDA / ROCm / XPU driver mismatches or DLL load-order issues:**
  - *Outdated NVIDIA driver:* Update to **≥ 580** for CUDA 13.2 (required for Blackwell) or **≥ 528.33** for CUDA 12.6, then run:
    ```powershell
    .\.venv\Scripts\python.exe src\Install_Dependencies.py --refresh-backend
    ```
  - *AMD GPU ignored on Windows 11:* Confirm `winver` reports **Windows 11 25H2 (build `26200` or newer)** and an AMD driver supporting ROCm 10.1 is installed.
  - *Intel GPU listed as `Microsoft Basic Display Adapter`:* Install the official Intel graphics driver before running `--refresh-backend`.
  - *Windows DLL load order:* EMAP-SSN pre-loads `unicodedata` and imports PyTorch before Qt to avoid OpenGL/CRT search-path conflicts, and the launchers sanitize external `PYTHONPATH`/`QT_PLUGIN_PATH` variables. Avoid launching from an activated Conda shell that injects conflicting Qt or OpenGL DLLs onto `PATH`.
- **Long path errors (`> 260` characters) when writing `.pdb` structures or deep cache paths:**
  Enable Win32 Long Paths in an **Administrator** PowerShell and reboot:
  ```powershell
  New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
  ```
  Keeping the project near the drive root (for example `C:\SSN\`) is still recommended because external tools such as NCBI BLAST+ may not be long-path aware.
- **Duplicate Hugging Face cache files:** Enable **Developer Mode** in Windows Settings so `huggingface_hub` can create symlinks without administrator elevation.
- **QtWebEngine sheared/black help panel in Tools:** `EMAPSSN_Tools.py` automatically adds `--disable-gpu` to `QTWEBENGINE_CHROMIUM_FLAGS` on Windows to keep the static documentation pane on Chromium's software renderer.

### Linux

- **Blank, black, or failing VisPy canvas on Wayland (`Error drawing visual`):**
  Qt's native Wayland plugin can create an OpenGL ES context while VisPy compiles desktop GLSL shaders. `EMAPSSN_Viewer.py` and `Desktop_Launcher_Monitor.py` automatically set `QT_QPA_PLATFORM=xcb` on Wayland sessions (preserving `offscreen` for headless runs) so the Viewer uses XWayland's desktop OpenGL context.
- **Missing Qt6 / XCB / OpenGL / QtWebEngine system libraries:**
  - *Ubuntu / Debian:* `install.sh` and the desktop launchers inspect required packages (`libgl1`, `libfontconfig1`, `libfreetype6`, `fontconfig`, `libxcb-cursor0`, `libxcb-*`, `libxkbcommon-x11-0`, `libegl1`, `libgbm1`, `libnss3`, `libnspr4`, `libxslt1.1`, `libglib2.0-0[t64]`, `libasound2[t64]`, `libcups2[t64]`, etc.) and print the exact `sudo apt install` command before startup.
  - *Fedora / RHEL:* Install the equivalent libraries manually before launching:
    ```bash
    sudo dnf install nss nspr libXcomposite libXdamage libXrandr libxkbcommon-x11 \
                     libXtst mesa-libgbm mesa-libEGL libxslt alsa-lib cups-libs \
                     xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms \
                     xcb-util-renderutil mesa-libGL fontconfig freetype glib2 \
                     libXfixes libxkbfile libgomp
    ```
  - *NCBI BLAST+ minimal-install error (`libgomp.so.1` missing):* Install `libgomp1` (Debian/Ubuntu) or `libgomp` (Fedora/RHEL).
- **EMAP-SSN Tools crashes or exits inside Chromium (containers / hardened kernels):**
  `EMAPSSN_Tools.py` already adds `--disable-gpu` on Linux to avoid blank GBM/Vulkan surfaces. Where Chromium's sandbox cannot initialize (containers, restricted user namespaces), launch with:
  ```bash
  QTWEBENGINE_CHROMIUM_FLAGS=--no-sandbox ./emapssn_tools
  ```
- **AMD ROCm `/dev/kfd` permission errors or GPU not detected:**
  Verify `/dev/kfd` exists and is readable/writable, add your user to the `render` and `video` groups, log out and back in, and refresh the backend:
  ```bash
  sudo usermod -aG render,video "$USER"
  # After re-login:
  ./.venv/bin/python src/Install_Dependencies.py --refresh-backend
  ```
  Confirm `ls /sys/class/kfd/kfd/topology/nodes` shows your GPU node and check `python src/Detect_GPU.py --json` for the exact reason if a card was skipped.
- **Mesa / OpenGL compatibility & headless servers:**
  Verify desktop OpenGL availability (`glxinfo | grep "OpenGL version"`). On VMs or remote displays without hardware OpenGL acceleration, `LIBGL_ALWAYS_SOFTWARE=1` forces Mesa software OpenGL; headless CLI/MCP sessions use `QT_QPA_PLATFORM=offscreen`.
- **`unable to lock file` when opening an HDF5 network on NFS:**
  Network filesystems often block POSIX `flock` used by HDF5. Launch with:
  ```bash
  HDF5_USE_FILE_LOCKING=FALSE ./emapssn
  ```
- **Desktop icon exits immediately:**
  When a system library is missing or the start-up screen fails, the launcher opens a terminal that stays open until you press Enter so the error and any required `sudo apt install` command remain visible.

### macOS

- **Verify native Apple Silicon (`arm64`), not Rosetta 2 (`x86_64`):**
  Run `uname -m` in Terminal — it must print `arm64`. Launching from a Rosetta-translated Terminal reports `x86_64` and is refused by both `Install_Dependencies.py` and `BLAST_Download.py`.
- **iCloud-synced folders (`Desktop`, `Documents`, `Downloads`) prevent windows from starting:**
  iCloud can set macOS's `UF_HIDDEN` (`0x8000`) flag on files inside `.venv` (`pyvenv.cfg`, `.pth` files, `libqcocoa.dylib`), causing Python and Qt to silently skip them (`Install_Dependencies.py --check-only` detects this and exits with code `11`). Move the EMAP-SSN directory to a non-synced location (such as `~/EMAP-SSN`) and re-run `./install.sh`, which also runs `chflags -R nohidden .venv`.
- **Gatekeeper, quarantine, and Finder environment variables:**
  - Locally unpacked scripts or ad-hoc signed NCBI BLAST+ binaries may prompt macOS Gatekeeper on first run. Allow them in **System Settings → Privacy & Security**, or clear quarantine attributes on a verified local download if needed (`xattr -dr com.apple.quarantine <folder>`).
  - Finder-launched `.app` bundles do not inherit variables defined in `~/.zshrc` or `~/.bash_profile` (only `/opt/homebrew/bin:/usr/local/bin` is appended for `uv`). Run `src/bin/EMAPSSN.sh` or `src/bin/EMAPSSN_Tools.sh` from Terminal when custom shell environment variables are required.
- **Apple MPS fallbacks:**
  If an operation or unified-memory pressure fails on MPS, switch the tool or layout device selector to `cpu`, or re-run `./.venv/bin/python src/Install_Dependencies.py --refresh-backend`. Remember that `UMAP`, `PaCMAP`, and tiled `Embedding_SSEARCH` do not run on MPS.
- **Retina / HiDPI scaling & zero-mm display DPI guard:**
  The Viewer queries Qt's `devicePixelRatioF()` for Retina rendering, and `src/desktop/Viewer_Dpi.py` guards VisPy's `get_dpi()` against external or virtual displays reporting `0 mm` physical size — falling back cleanly to `96 dpi` instead of raising `ZeroDivisionError` inside `SceneCanvas` (while honoring any explicit `vispy.config['dpi']`).
