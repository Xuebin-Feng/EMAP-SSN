# <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/square-terminal-dark.svg"><img src="assets/icons/square-terminal-light.svg" width="22" height="22" alt=""></picture> Linux and macOS Testing Guide

[Back to README](../README.md) · [Compatibility Guide](compatibility.md) · [Quick Start Manual](quickstart.html) · [Viewer Command Reference](list_of_commands.html)

This playbook provides a practical, copy-pasteable verification plan for testing **EMAP-SSN** end to end on **Linux (`x86_64`)** first, and then on **macOS (Apple Silicon `arm64`)** once a MacBook is available. Every command, file path, flag, and environment variable below matches the current source checkout.

### Two-Stage Verification Plan

1. **Stage 1 — Linux (`x86_64`)**: Complete [Part 1](#part-1--linux-x86_64-testing-playbook) (host preflight, `./install.sh`, dependency & accelerator validation, automated test passes, and Linux watchpoints), then execute the full [Part 3 Shared Interactive Checklist](#part-3--shared-end-to-end-interactive-gui--workflow-checklist) on your Linux session(s) (X11 and/or Wayland/XWayland).
2. **Stage 2 — macOS (Apple Silicon `arm64`)**: Complete [Part 2](#part-2--macos-apple-silicon-arm64-testing-playbook) (native `arm64` preflight, `.app` bundle setup, MPS verification, automated tests, and macOS watchpoints), then execute the exact same [Part 3 Shared Interactive Checklist](#part-3--shared-end-to-end-interactive-gui--workflow-checklist) so both operating systems are held to identical acceptance criteria.
3. **Sign-Off & Diagnostics**: Record results in [Part 4](#part-4--passfail-sign-off-matrix--diagnostic-collection) and capture a diagnostic bundle if any step fails.

> [!NOTE]
> **Windows-only components are excluded automatically.** The optional `opt_vr` VR viewer submodule runs on Windows only (`platforms = ["win32"]` in `tests/sections.toml`). Use a plain `git clone` without `--recurse-submodules` on Linux and macOS; `tests/run_sections.py --all` skips `opt_vr_core` and `opt_vr_config` automatically as `platform`.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/settings-dark.svg"><img src="assets/icons/settings-light.svg" width="18" height="18" alt=""></picture> Part 1 — Linux (`x86_64`) Testing Playbook

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/info-dark.svg"><img src="assets/icons/info-light.svg" width="16" height="16" alt=""></picture> 1.1 Host Preflight & System Libraries

Run this preflight block before cloning to verify host architecture (`x86_64`), glibc floor (`>= 2.34` for Qt 6.11), display session (`x11` vs `wayland`), OpenGL renderer, GPU hardware, and device group permissions:

```bash
echo "=== OS & Kernel ==="
cat /etc/os-release | grep -E '^(PRETTY_NAME|ID|ID_LIKE|VERSION_ID|UBUNTU_CODENAME)='
uname -srm
ldd --version | head -n 1

echo "=== Display & OpenGL ==="
echo "XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-unset}  DISPLAY=${DISPLAY:-unset}  WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset}"
command -v glxinfo >/dev/null && glxinfo -B | grep -Ei 'vendor|renderer|version|direct rendering' || echo "glxinfo not installed (install mesa-utils / glx-utils)"

echo "=== GPUs & Compute Runtimes ==="
lspci -Dnnk | grep -Ei -A3 'vga|3d|display|processing accelerators'
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
command -v rocminfo >/dev/null && rocminfo | grep -Ei 'Marketing Name|Name:\s+gfx' | head -n 12
command -v rocm_agent_enumerator >/dev/null && rocm_agent_enumerator -name
ls -l /dev/kfd /dev/dri/renderD* 2>/dev/null || true
ls /sys/class/kfd/kfd/topology/nodes 2>/dev/null | head -n 10 || true

echo "=== User Groups (ROCm / Intel XPU need render & video) ==="
groups
```

- [ ] Architecture is `x86_64` (`amd64`) and glibc is **2.34 or newer** (Ubuntu 22.04+, Debian 12+, Fedora 35+, Arch).
- [ ] On **AMD ROCm** hosts: `/dev/kfd` exists and is readable/writable by your user, and `groups` includes `render` and `video` (if not, run `sudo usermod -aG render,video "$USER"` and log out/back in).
- [ ] On **Intel XPU** hosts: `groups` includes `render` (and `video` where required by the distro) and `/dev/dri/renderD*` is accessible.
- [ ] On **NVIDIA CUDA** hosts: `nvidia-smi` succeeds and reports driver **>= 580** for CUDA 13.2 (required for Blackwell / compute capability > 9.0) or **>= 525.60.13** for CUDA 12.6 (compute capability 5.0–9.0).

#### Required Linux GUI & Runtime System Packages

PySide6 (`xcb` platform plugin), QtWebEngine (embedded Chromium help view in Tools), VisPy OpenGL, and NCBI BLAST+ 2.17.0 depend on system shared libraries that `pip` and `uv` cannot install.

- **Ubuntu / Debian** (auto-checked by `./install.sh` and `src/bin/EMAPSSN*.sh`, which detect `t64` package renames on Ubuntu 24.04+ / Debian 13+ automatically; `libgomp1` is also needed by BLAST+ 2.17.0):

  ```bash
  # Ubuntu 24.04+ / Debian 13+ (64-bit time_t "t64" package names)
  sudo apt update
  sudo apt install -y \
    curl libgl1 libfontconfig1 libfreetype6 fontconfig libglib2.0-0t64 \
    libx11-xcb1 libxcb1 libxcb-cursor0 libxcb-glx0 libxcb-icccm4 libxcb-image0 \
    libxcb-keysyms1 libxcb-randr0 libxcb-render0 libxcb-render-util0 \
    libxcb-shape0 libxcb-shm0 libxcb-sync1 libxcb-util1 libxcb-xfixes0 \
    libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0 \
    libnss3 libnspr4 libxcomposite1 libxdamage1 libxrandr2 libxtst6 \
    libgbm1 libegl1 libxslt1.1 libxfixes3 libxkbfile1 \
    libasound2t64 libcups2t64 libgomp1 mesa-utils
  ```

  > [!NOTE]
  > On **Ubuntu 22.04 / Debian 12**, replace `libglib2.0-0t64`, `libasound2t64`, and `libcups2t64` with `libglib2.0-0`, `libasound2`, and `libcups2`. `./install.sh` automatically inspects `apt-cache` and suggests the exact names for your release.

- **Fedora / RHEL**:

  ```bash
  sudo dnf install -y \
    curl nss nspr libXcomposite libXdamage libXrandr libxkbcommon-x11 \
    libXtst mesa-libgbm mesa-libEGL libxslt alsa-lib cups-libs \
    xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms \
    xcb-util-renderutil mesa-libGL fontconfig freetype glib2 \
    libXfixes libxkbfile libgomp glx-utils
  ```

- **Arch Linux** (provisional; not upstream-tested):

  ```bash
  sudo pacman -S --needed \
    curl mesa libglvnd fontconfig freetype2 glib2 \
    libxcb xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms \
    xcb-util-renderutil libxkbcommon-x11 \
    nss nspr libxcomposite libxdamage libxrandr libxtst \
    libxslt alsa-lib libcups libxfixes libxkbfile gcc-libs mesa-utils
  ```

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/download-dark.svg"><img src="assets/icons/download-light.svg" width="16" height="16" alt=""></picture> 1.2 Fresh Clone, Installer & Desktop Integration (`./install.sh`)

```bash
git clone https://github.com/Xuebin-Feng/EMAP-SSN.git
cd EMAP-SSN
chmod +x install.sh
./install.sh
```

During `./install.sh`, verify the interactive prompts and generated artifacts:

- [ ] On Ubuntu/Debian, any missing GUI packages are reported with an exact `sudo apt install` prompt; once installed, rerunning `./install.sh` reports zero missing packages.
- [ ] Root symlinks and `.desktop` files are created cleanly:
  ```bash
  ls -la emapssn emapssn_tools emapssn.desktop emapssn_tools.desktop
  ls -la ~/.local/share/applications/emapssn*.desktop 2>/dev/null || true
  ```
- [ ] Icons referenced by `emapssn.desktop` and `emapssn_tools.desktop` exist (`src/bin/logos/viewer_logo_large.png`, `src/bin/logos/tool_logo_large.png`) and `Exec=` points to `"<PROJECT_ROOT>/src/bin/EMAPSSN_Desktop_Launcher.sh" viewer|tools` with `StartupWMClass=emapssn` / `emapssn_tools`.
- [ ] If replacing an older checkout's application-menu entries under GNOME Shell, log out and back in if the menu still launches the previous path.

#### First-Launch Environment Bootstrap & Accelerator Sanity Check

Bootstrap `.venv` deterministically from the terminal with `--setup-only` (or launch `emapssn.desktop` / `./emapssn` to verify the automatic first-run terminal flow):

```bash
./src/bin/EMAPSSN.sh --setup-only
./src/bin/EMAPSSN.sh --check-only
./src/bin/EMAPSSN_Tools.sh --check-only
```

Inspect the managed Python 3.13 interpreter, hardware detection report, saved backend state, package consistency, and PyTorch runtime:

```bash
./.venv/bin/python --version
./.venv/bin/python src/Detect_GPU.py --json | ./.venv/bin/python -m json.tool | head -n 60
cat .venv/ssn_backend.json | ./.venv/bin/python -m json.tool | grep -E '"schema"|"backend"|"description"|"torch_version"|"esm_version"|"transformers_version"|"spec"|"success"'
cat .venv/ssn_esm_stack.json
```

Verify package consistency through the installer validator (and optionally inspect raw `uv pip check`):

```bash
UV_BIN=$(command -v uv || echo "$HOME/.local/bin/uv")
./.venv/bin/python src/Install_Dependencies.py --check-only --uv-executable "$UV_BIN" --venv .venv
"$UV_BIN" pip check --python ./.venv/bin/python || true
```

> [!IMPORTANT]
> **Expected `uv pip check` output on Linux `x86_64`:** `esm==3.4.1.post1` is installed with `--no-deps` against pinned `torch==2.14.0` and `transformers==5.17.0`, and intentionally omits the ESMFold2-only CUDA 13 kernel packages `cuequivariance-torch` and `cuequivariance-ops-torch-cu13`. Raw `uv pip check` will therefore report up to **4 expected `esm` incompatibilities**. `src/Install_Dependencies.py --check-only` validates every line strictly and must exit `0` with `Installed package consistency: passed with N expected esm deviation(s)`. Any other package incompatibility is a real failure.

Run a quick PyTorch + runtime GPU kernel self-check:

```bash
./.venv/bin/python -c '
import sys, torch
sys.path.insert(0, "src")
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| hip:", torch.version.hip)
if torch.cuda.is_available():
    dev = torch.device("cuda:0")
    print("CUDA/ROCm device 0:", torch.cuda.get_device_name(0))
    assert (torch.ones(4, device=dev) + 1).sum().item() == 8.0
    from utilities import Layout_GPU_Kernels, Align_GPU_Kernels
    print("Layout_GPU_Kernels 2D:", Layout_GPU_Kernels.layout_kernels(dev, 2) is not None)
    print("Align_GPU_Kernels:", Align_GPU_Kernels.align_kernels(dev) is not None)
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    dev = torch.device("xpu:0")
    print("Intel XPU device 0:", torch.xpu.get_device_name(0))
    assert (torch.ones(4, device=dev) + 1).sum().item() == 8.0
else:
    print("Running on CPU backend.")
    assert (torch.ones(4) + 1).sum().item() == 8.0
print("OK")
'
```

- [ ] `.venv/bin/python --version` reports **Python 3.13.x**.
- [ ] `.venv/ssn_backend.json` has `"schema": 6` and the expected `active_backend` (`cuda132`, `cuda126`, `rocm`, `xpu`, or `cpu`) with `"success": true` in `validated_devices`.
- [ ] `.venv/ssn_esm_stack.json` exists and `Install_Dependencies.py --check-only` exits `0`.
- [ ] If an NVIDIA or AMD GPU is installed, both `Layout_GPU_Kernels` and `Align_GPU_Kernels` compile, pass their float64/CPU reference self-check, and cache binaries under `~/.cache/emap-ssn/gpu_kernels` (if a GPU driver was updated later, retry with `./.venv/bin/python src/Install_Dependencies.py --refresh-backend`).

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/check-dark.svg"><img src="assets/icons/check-light.svg" width="16" height="16" alt=""></picture> 1.3 Automated Test Suite (Headless + Live Display)

First list all registered test sections and confirm `opt_vr_core` / `opt_vr_config` show `(Windows only)`:

```bash
./.venv/bin/python tests/run_sections.py --list
```

#### Pass 1 — Headless / Offscreen Suite

`tests/__init__.py` sets `QT_QPA_PLATFORM=offscreen` by default and isolates all `SSN_*` environment variables, settings, logs, and temp folders per section. Start with the fast core compute + platform sections, then run the full offscreen suite (skipping `fold_webgl`, which requires a GPU WebGL context):

```bash
# Quick core sanity pass (compute, caches, launchers, GPU detection)
QT_QPA_PLATFORM=offscreen ./.venv/bin/python tests/run_sections.py platform layout caches alignment embeddings

# Full offscreen test suite (all Linux-applicable sections except WebGL)
QT_QPA_PLATFORM=offscreen ./.venv/bin/python tests/run_sections.py --all --skip fold_webgl
```

> [!TIP]
> Inside containers or hardened kernels where Chromium's user-namespace sandbox cannot start, QtWebEngine sections (`tools`, `theme`, `tree_*`, `fold_*`) may crash in Chromium unless you export:
> ```bash
> export QTWEBENGINE_CHROMIUM_FLAGS="--disable-gpu --no-sandbox"
> ```
> Reduce parallelism with `-j 2` on machines with limited RAM (especially during the `tree_*` and `fold_*` QtWebEngine sections).

- [ ] Core pass (`platform layout caches alignment embeddings`) passes with `0` failures and `0` errors.
- [ ] Full offscreen pass (`--all --skip fold_webgl`) passes with `0` failures and `0` errors (and `opt_vr_core`, `opt_vr_config` report `platform` skip).

#### Pass 2 — Live Display Suite (X11 and/or Wayland) & Desktop Probe

From an active graphical desktop session (with `DISPLAY` or `WAYLAND_DISPLAY` set and **without** `--disable-gpu`):

```bash
# Real WebGL Mol* canvas verification (requires GPU WebGL in child Chromium process)
unset QTWEBENGINE_CHROMIUM_FLAGS
./.venv/bin/python tests/run_sections.py fold_webgl
```

Next, exercise the real desktop launch chain (`.desktop` / `EMAPSSN_Desktop_Launcher.sh` → splash screen → monitor → Config/Tools windows) using the built-in **Desktop Probe** (`tests/desktop_probe/README.md`):

```bash
P="./.venv/bin/python tests/desktop_probe/probe.py"
$P install
$P on --fresh

$P step "1 launch Config via desktop launcher"
./src/bin/EMAPSSN_Desktop_Launcher.sh viewer &
$P wait --kind config --title "Configuration" --timeout 60
$P do --kind config windows
$P do --kind config capture

$P step "2 launch Tools via desktop launcher"
./src/bin/EMAPSSN_Desktop_Launcher.sh tools &
$P wait --kind tools --title "Tools" --timeout 60
$P do --kind tools windows
$P do --kind tools capture

$P timeline
$P sheet
```

Inspect the generated visual report at `temp/desktop_probe/out/contact-sheet.html` in your browser, close the launched windows, and **always remove the probe hook** afterward:

```bash
$P do --kind config close
$P do --kind tools close
$P off
$P uninstall
```

> [!NOTE]
> On XWayland with the NVIDIA driver, `QWidget.grab()` of VisPy's `QOpenGLWidget` canvas may report `drawn_elsewhere` with a flat colour. If that happens when probing a Viewer window, capture via the Viewer's own command (`$P do --kind viewer viewer_command command="print canvas"`) and attach the saved image with `$P attach <path> --caption canvas`.

- [ ] `fold_webgl` passes on a GPU-accelerated desktop (or reports an explicit skip only on pure software/headless VMs).
- [ ] `probe.py timeline` records clean `process_start → splash shown/painted → window shown → splash closed` transitions with no errors in `temp/desktop_probe/out/procs/*/errors.log`.
- [ ] `probe.py off` and `probe.py uninstall` completed so no `.pth` hook remains in `.venv`.

#### Pass 3 — Repository Consistency Checks

```bash
./.venv/bin/python src/resources/languages/Update_Translations.py --check
./.venv/bin/python src/resources/icons/Update_Icons.py --check
./.venv/bin/python src/resources/languages/Docs_Translation.py check
./.venv/bin/python src/resources/languages/Docs_Translation.py generate --check
```

- [ ] All four repository consistency commands exit `0`.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/eye-dark.svg"><img src="assets/icons/eye-light.svg" width="16" height="16" alt=""></picture> 1.4 Linux-Specific Interactive Watchpoints

Verify these Linux-specific behaviors manually during your interactive session:

- [ ] **X11 vs. Wayland (`QT_QPA_PLATFORM=xcb` routing):**
  * On a **Wayland** session (`$XDG_SESSION_TYPE=wayland`), verify that `src/bin/EMAPSSN.sh` and `src/EMAPSSN_Viewer.py` automatically switch to `QT_QPA_PLATFORM=xcb` (XWayland) so VisPy 0.16 desktop GLSL shaders compile with zero `Error drawing visual` errors and zero black canvas frames.
  * Verify `src/bin/EMAPSSN_Tools.sh` defaults to `xcb` on Wayland, and optionally test explicit Wayland override (`QT_QPA_PLATFORM=wayland ./emapssn_tools`) if desired.
  * Verify fallback console launch mode works cleanly: `./src/bin/EMAPSSN_Desktop_Launcher.sh viewer --console` and `./src/bin/EMAPSSN_Desktop_Launcher.sh tools --console`.
- [ ] **Splash Screen, Taskbar Grouping & Single-Instance Handover:**
  * Launch from the system application menu or `.desktop` file: splash opens without a terminal, **Show details** streams live lines with **Copy** and **Open log**, and splash closes automatically when the window is ready (unless details are open).
  * Confirm taskbar/dock groups the splash and window under one icon (`emapssn` / `emapssn_tools`). Note: on native Wayland, the splash itself runs on Wayland (while Config/Viewer run on XWayland), so the compositor chooses its initial position; on X11 it briefly stays above other windows (~2.5 s) so it does not open hidden behind the focused window.
  * Click the `.desktop` entry (or run `./emapssn` / `./emapssn_tools`) a second time while Config or Tools is already open: confirm the existing window is brought to the front (or activated) instead of opening a duplicate instance.
- [ ] **QtWebEngine Embedded Help in Tools GUI:**
  * Open **EMAP-SSN Tools** and click through multiple tool tabs to confirm the right-hand Markdown help panel renders cleanly in both Light and Dark mode (`EMAPSSN_Tools.py` automatically appends `--disable-gpu` to `QTWEBENGINE_CHROMIUM_FLAGS` on Linux to avoid Wayland GBM/Vulkan blank surfaces).
  * If running in a container or VM with small `/dev/shm` (`df -h /dev/shm`) or restricted user namespaces, confirm `QTWEBENGINE_CHROMIUM_FLAGS="--disable-gpu --no-sandbox" ./emapssn_tools` resolves Chromium renderer crashes.
- [ ] **High-DPI & Fractional Display Scaling (125% / 150% / 200%):**
  * Test at non-100% desktop scaling (if available): check VisPy Viewer node sizing, hover hit-testing accuracy, box-selection alignment, text sharpness, Session Card spacing, and Config Layout Cache Card thumbnails.
- [ ] **BLAST+ 2.17.0 Automatic Download (`linux-x86_64`):**
  * In **EMAP-SSN Tools → BLAST / Substitution Matrix**, click **Download** beside `BLASTP Directory`. Confirm it downloads `ncbi-blast-2.17.0+-x64-linux.tar.gz`, verifies SHA-256, extracts `blastp` and `makeblastdb` (`0755`), passes `blastp -version` (confirming `libgomp.so.1` is present), and populates `BLASTP Directory`.
  * Run a small BLAST job and verify `BLAST_USAGE_REPORT=false` (privacy opt-out) works cleanly.
- [ ] **External Browser & File Manager Openers (`Desktop_Open.py`):**
  * Open all 5 web plugins from the Viewer (`meta`, `esmfold`, `agent`, `dca`, `tree`) and confirm they open in your default Linux browser (`$BROWSER` or `xdg-open` / `gio open`).
  * Click folder/log-open buttons in Config, Tools, and Viewer Console; confirm your file manager opens the target directory and that closing EMAP-SSN afterward **neither closes the browser/file manager nor hangs shutdown**.
- [ ] **CUDA / ROCm Live Layout Simulation & Fallback / OOM Recovery (GPU hosts):**
  * In the Viewer on a CUDA or ROCm host, run `play` on a network with >= 512 active nodes or >= 5,000 edges to exercise `Viewer_Live_Sim.py` on GPU; verify smooth 60 Hz frames and live parameter edits.
  * Verify manual fallback toggle works cleanly: launch with `SSN_LAYOUT_GPU_KERNELS=0 ./emapssn` (and `SSN_ALIGN_GPU_KERNELS=0 ./emapssn_tools`) to confirm clean PyTorch/CPU fallback without crashes.
  * On AMD ROCm hosts specifically: watch the layout log carefully during first run — `Layout_GPU_Kernels.py` and `Align_GPU_Kernels.py` compile with `hiprtc` and self-check against float64/CPU reference values on first use (untested on AMD hardware prior to your run). Record whether the self-check passes or falls back cleanly.
  * If testing from an NFS or network-mounted home directory, verify `HDF5_USE_FILE_LOCKING=FALSE` resolves any HDF5 `unable to lock file` error.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/sparkles-dark.svg"><img src="assets/icons/sparkles-light.svg" width="18" height="18" alt=""></picture> Part 2 — macOS (Apple Silicon `arm64`) Testing Playbook

> [!IMPORTANT]
> **Run Stage 2 on a real Apple Silicon MacBook (`arm64`) running macOS 14 (Sonoma) or newer.** Intel (`x86_64`) Macs and Rosetta 2 `x86_64` shells are unsupported because the pinned PyTorch 2.14.0 runtime targets Apple Silicon `arm64` only.

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/info-dark.svg"><img src="assets/icons/info-light.svg" width="16" height="16" alt=""></picture> 2.1 Host Preflight

Run this preflight block in Terminal to verify native `arm64` execution (not Rosetta!), macOS version, Xcode Command Line Tools, disk space, and unified memory:

```bash
echo "=== Architecture & Rosetta Check ==="
uname -srm
echo "proc_translated=$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)  (must be 0)"

echo "=== macOS Version & Hardware ==="
sw_vers
sysctl -n machdep.cpu.brand_string
sysctl -n hw.memsize | awk '{printf "Unified Memory: %.1f GiB\n", $1/1073741824}'
system_profiler SPDisplaysDataType | grep -Ei 'Chipset Model|Metal|Resolution|Retina'

echo "=== Xcode CLT & Disk Space ==="
xcode-select -p
git --version
df -h "$HOME"
```

- [ ] `uname -m` outputs **`arm64`** and `sysctl.proc_translated` outputs **`0`** (native Apple Silicon shell, not Rosetta `x86_64`).
- [ ] `sw_vers` reports **macOS 14.0 or newer** (required by `MACOS_MIN_VERSION = (14, 0)`, PyTorch 2.14.0, and BLAST+ 2.17.0 `macos-arm64`).
- [ ] `xcode-select -p` prints a valid path and `git --version` succeeds without opening a GUI Xcode CLT install dialog (if missing, run `xcode-select --install` first).
- [ ] At least **15–20 GiB** free disk space is available for `.venv`, Hugging Face model caches, and benchmark temporary files.

> [!WARNING]
> **Do NOT clone EMAP-SSN inside `~/Desktop`, `~/Documents`, `~/Downloads`, or `~/Library/Mobile Documents`.**
> iCloud Drive can set macOS's `UF_HIDDEN` (`0x8000`) flag on `.venv/pyvenv.cfg`, `.pth` files, or `libqcocoa.dylib`, which prevents Qt and Python from starting (exit code `11` from `Install_Dependencies.py --check-only`). Clone into a local unsynced path such as `~/Projects/EMAP-SSN` or `~/EMAP-SSN`. If a copy was previously inside an iCloud folder, move it out and rerun `./install.sh` (which automatically runs `chflags -R nohidden .venv`).

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/download-dark.svg"><img src="assets/icons/download-light.svg" width="16" height="16" alt=""></picture> 2.2 Fresh Clone, Installer & `.app` Bundle Integration (`./install.sh`)

```bash
mkdir -p "$HOME/Projects"
cd "$HOME/Projects"
git clone https://github.com/Xuebin-Feng/EMAP-SSN.git
cd EMAP-SSN
chmod +x install.sh
./install.sh
```

Verify the generated macOS `.app` bundles:

```bash
ls -la "EMAP-SSN.app/Contents" "EMAP-SSN Tools.app/Contents"
cat "EMAP-SSN.app/Contents/Info.plist"
```

- [ ] `EMAP-SSN.app` and `EMAP-SSN Tools.app` are created in the project root with executable `Contents/MacOS/launcher`, `Contents/Resources/start.command`, and `Info.plist` containing `LSMinimumSystemVersion` (`14.0`) and `LSUIElement` (`true`).
- [ ] `./install.sh` did **not** print an iCloud synced-folder warning.

#### First-Launch Bootstrap, Dock Name Links & MPS Sanity Check

Bootstrap `.venv` via `--setup-only` (or double-click `EMAP-SSN.app` in Finder to test the first-run `start.command` Terminal fallback):

```bash
./src/bin/EMAPSSN.sh --setup-only
./src/bin/EMAPSSN.sh --check-only
./src/bin/EMAPSSN_Tools.sh --check-only
```

Inspect the managed Python 3.13 `macosx_arm64` environment, Dock-name symlinks, hardware detection, and MPS runtime:

```bash
./.venv/bin/python --version
file ./.venv/bin/python
ls -la ".venv/bin/EMAP-SSN" ".venv/bin/EMAP-SSN Tools"
./.venv/bin/python src/Detect_GPU.py --json | ./.venv/bin/python -m json.tool
cat .venv/ssn_backend.json | ./.venv/bin/python -m json.tool | grep -E '"schema"|"backend"|"description"|"torch_version"|"esm_version"|"transformers_version"|"spec"|"success"'
cat .venv/ssn_esm_stack.json
```

Validate package consistency (on macOS, raw `uv pip check` reports the **2 expected `esm` version deviations** for `torch==2.14.0` and `transformers==5.17.0`; `Install_Dependencies.py --check-only` validates and accepts them):

```bash
UV_BIN=$(command -v uv || ([ -x "$HOME/.local/bin/uv" ] && echo "$HOME/.local/bin/uv") || echo "/opt/homebrew/bin/uv")
./.venv/bin/python src/Install_Dependencies.py --check-only --uv-executable "$UV_BIN" --venv .venv
"$UV_BIN" pip check --python ./.venv/bin/python || true
```

Run a PyTorch MPS tensor, `bfloat16`, and memory-API sanity check (matching `src/Embedding_Alignment_Engine.py`):

```bash
./.venv/bin/python -c '
import torch
print("torch:", torch.__version__)
print("mps built:", torch.backends.mps.is_built(), "| mps available:", torch.backends.mps.is_available())
assert torch.backends.mps.is_available(), "MPS is unavailable"
x = torch.ones(4, device="mps") + 1
torch.mps.synchronize()
assert x.sum().item() == 8.0
print("recommended_max_memory (GiB):", round(torch.mps.recommended_max_memory() / (1024**3), 2))
a = torch.randn(4, 8, device="mps", dtype=torch.bfloat16)
b = torch.randn(8, 3, device="mps", dtype=torch.bfloat16)
c = a @ b
torch.mps.synchronize()
print("MPS bfloat16 matmul shape:", tuple(c.shape), "| finite:", bool(torch.isfinite(c).all()))
torch.mps.empty_cache()
print("OK")
'
```

- [ ] `file ./.venv/bin/python` confirms `Mach-O 64-bit executable arm64` (Python 3.13.x).
- [ ] `.venv/bin/EMAP-SSN` and `.venv/bin/EMAP-SSN Tools` are symlinks pointing to `python` (so macOS Dock and menu bar show `EMAP-SSN` / `EMAP-SSN Tools` instead of `python`).
- [ ] `Detect_GPU.py --json` selects `"backend": "mps"`, `"vendor": "APPLE"`, and `.venv/ssn_backend.json` validates `"spec": "mps"` with `"success": true`.
- [ ] `Install_Dependencies.py --check-only` exits `0` and the PyTorch MPS + `bfloat16` check prints `OK`.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/check-dark.svg"><img src="assets/icons/check-light.svg" width="16" height="16" alt=""></picture> 2.3 Automated Test Suite on macOS

#### Pass 1 — Headless / Offscreen Suite

```bash
# Quick core pass first (verify ARM64 Numba & MPS compatibility immediately)
QT_QPA_PLATFORM=offscreen ./.venv/bin/python tests/run_sections.py platform layout caches alignment embeddings

# Full offscreen suite
QT_QPA_PLATFORM=offscreen ./.venv/bin/python tests/run_sections.py --all --skip fold_webgl
```

> [!NOTE]
> **Expected macOS / ARM64 tolerances already encoded in the suite:**
> - `tests/test_layout_engine_ssn.py`: On `arm64`, 2D and 3D Numba kernels contract FMA instructions differently (~`1e-8`), so `test_three_dimensional_kernel_reduces_to_the_two_dimensional_one` compares to `rtol=1e-5, atol=1e-5` on `arm64` instead of x86_64 bit-equality.
> - `tests/test_esmfold_shell_webgl.py`: macOS ColorSync shifts canvas readback by 1–2 per channel (`#fafafa` → `#f9f9f9`), so `PIXEL_TOLERANCE = 2` is applied on `darwin`.

- [ ] Core pass and full offscreen pass complete with `0` failures and `0` errors (`opt_vr_core` and `opt_vr_config` skipped as `platform`).

#### Pass 2 — Live Cocoa Display, WebGL & Desktop Probe

From an interactive macOS desktop session:

```bash
# Real WebGL Mol* canvas verification on Apple GPU / Metal-backed Chromium
unset QTWEBENGINE_CHROMIUM_FLAGS
./.venv/bin/python tests/run_sections.py fold_webgl
```

Verify live Cocoa launches, DPI, bundled `Noto Sans` + `Noto Sans SC` rendering, and QtWebEngine (note `EMAPSSN_Tools.py` keeps Chromium GPU compositing enabled on macOS) with the **Desktop Probe**:

```bash
P="./.venv/bin/python tests/desktop_probe/probe.py"
$P install
$P on --fresh

$P step "1 launch Config via .app bundle"
open "EMAP-SSN.app"
$P wait --kind config --title "Configuration" --timeout 60
$P do --kind config windows
$P do --kind config capture

$P step "2 launch Tools via .app bundle"
open "EMAP-SSN Tools.app"
$P wait --kind tools --title "Tools" --timeout 60
$P do --kind tools windows
$P do --kind tools capture

$P timeline
$P sheet
open temp/desktop_probe/out/contact-sheet.html
```

> [!TIP]
> Two macOS-specific Desktop Probe notes from `tests/desktop_probe/README.md`:
> 1. Qt ignores `setWindowTitle` on macOS `QMessageBox` dialogs, so target modal message boxes by class (`window=QMessageBox`).
> 2. Processes started from Terminal are not always the foreground active app, so pass an explicit `widget=...` to `probe.py do ... key` if needed.

Clean up after reviewing `contact-sheet.html`:

```bash
$P do --kind config close
$P do --kind tools close
$P off
$P uninstall
```

#### Pass 3 — Repository Consistency Checks

```bash
./.venv/bin/python src/resources/languages/Update_Translations.py --check
./.venv/bin/python src/resources/icons/Update_Icons.py --check
./.venv/bin/python src/resources/languages/Docs_Translation.py check
./.venv/bin/python src/resources/languages/Docs_Translation.py generate --check
```

- [ ] `fold_webgl`, Desktop Probe timeline/captures, and all 4 repo checks pass cleanly.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/eye-dark.svg"><img src="assets/icons/eye-light.svg" width="16" height="16" alt=""></picture> 2.4 macOS-Specific Interactive Watchpoints

Because macOS support has been written and unit-tested without prior live MacBook runs, pay close attention to each of these macOS-specific areas:

- [ ] **Retina 2× HiDPI Scaling in VisPy Viewer & Multi-Monitor Drag:**
  * Open a network on the built-in Retina display (`dpr = 2.0`): confirm node marker size, edge thickness, hover hit-testing, click-select, box-select rectangle alignment, and text label sharpness match logical coordinates accurately (zero 2× offset mismatch between cursor and picked node).
  * If an external 1× non-Retina monitor is connected, drag the Viewer and Config windows between displays and confirm DPI / scaling remains crisp and `Viewer_Dpi.py` prints no errors.
  * Export both PNG and SVG via `print` and verify resolution, text placement, and line weights look right.
- [ ] **Apple OpenGL Compatibility & `Viewer_Motion` Timer-Query Fallback:**
  * Apple deprecates OpenGL (2.1 compatibility / 4.1 core) and may refuse OpenGL 3.3 `ARB_timer_query` (`glQueryCounter`). Check `temp/logs/viewer-*.log` and Viewer Console: VisPy shaders must compile without fatal errors, the canvas must render cleanly, and `Viewer_Motion.GpuTimer` must fall back silently to edge-count / frame-interval motion LOD (`FALLBACK_EDGES_PER_FRAME = 1_500_000`) while panning/zooming with **Fewer Edges Drawn While Moving** enabled.
- [ ] **BLAST+ 2.17.0 Automatic Download (`macos-arm64`) & Gatekeeper:**
  * In **EMAP-SSN Tools**, click **Download** beside `BLASTP Directory`. Confirm it downloads `ncbi-blast-2.17.0+-aarch64-macosx.tar.gz`, verifies SHA-256, extracts `blastp` and `makeblastdb`, and succeeds on `blastp -version`.
  * Note that NCBI's `macos-arm64` binaries are ad-hoc linker-signed (`0x20002`) without Apple notarization. Direct Python `urllib` downloads normally do not attach `com.apple.quarantine`, so they should run immediately; if macOS Gatekeeper ever blocks execution (e.g., if downloaded manually via Safari), check and clear quarantine with:
    ```bash
    xattr -l <blast_folder>/blastp
    xattr -dr com.apple.quarantine <blast_folder>
    ```
- [ ] **MPS Compute vs. Numba CPU Layouts & Precision Edge Cases:**
  * Run `Generate_Embeddings` and `Align_Similarity_Matrix` with device set to **Auto Benchmark** and confirm MPS is selected, unified memory budgeting (`20%` / `2 GiB` reserve, 1 in-flight slot) prevents memory pressure, and `float16`/`bfloat16` outputs match expectations with zero `NaN`s.
  * Run **SSN**, **UMAP**, and **PaCMAP** layouts: on macOS these run on multi-threaded **Numba CPU** (there are no CUDA/ROCm runtime kernels on macOS). Confirm **Auto Benchmark** completes smoothly without MPS `float64` errors.
  * If any PyTorch model/op ever raises an unimplemented MPS kernel error, test whether `PYTORCH_ENABLE_MPS_FALLBACK=1 ./src/bin/EMAPSSN_Tools.sh` resolves it and record the exact model/op in your notes.
- [ ] **macOS Keyboard Shortcuts & Trackpad Ergonomics:**
  * Verify `Platform_Keys.py` and `page_text.js` display **`Cmd`** instead of `Ctrl` and **`Cmd+Shift+Z`** instead of `Ctrl+Y` throughout the Viewer HUD, Session Card tooltips, and web plugins.
  * Test both **`Cmd`** and **`Ctrl`** shortcuts in the Viewer (Undo `Cmd+Z`, Redo `Cmd+Shift+Z` and `Cmd+Y`, Copy `Cmd+C`, Select All `Cmd+A`, multi-select modifier).
  * Test MacBook trackpad two-finger scroll and pinch-to-zoom smoothly in the VisPy Viewer, and test `Cmd+Scroll` / `Ctrl+Scroll` / trackpad pinch horizontal zoom in **MSA & DCA Studio** (`dca.html`).
- [ ] **`.app` Bundles, Dock Name, Menu Bar, Single-Instance Handover, Finder & Browser:**
  * Double-click `EMAP-SSN.app` and `EMAP-SSN Tools.app` in Finder: confirm splash screen appears with **no Terminal window**, and the macOS Dock & top menu bar display **`EMAP-SSN`** / **`EMAP-SSN Tools`** (not `python`).
  * Double-click `EMAP-SSN.app` again while Configuration is open: confirm macOS activates the existing window instead of spawning a second Configuration window.
  * Click open-folder buttons in Config/Tools/Viewer Console to verify **Finder** reveals the folder via `open`.
  * Open all 5 web plugins from the Viewer in **Safari** (and **Chrome**, if installed), then close the Viewer and confirm Safari/Chrome remain open and Viewer exits cleanly.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/layers-dark.svg"><img src="assets/icons/layers-light.svg" width="18" height="18" alt=""></picture> Part 3 — Shared End-to-End Interactive GUI & Workflow Checklist

Execute every checklist below on **Linux** (Stage 1) and again on **macOS** (Stage 2). You can use the bundled 860-sequence metallo-beta-lactamase set (`src/resources/benchmark/benchmark_sequences.fasta`, or a smaller 50–100 sequence slice copied to `Input_Files/Sequence_Sets/`) to drive the full pipeline quickly.

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/wrench-dark.svg"><img src="assets/icons/wrench-light.svg" width="16" height="16" alt=""></picture> 3.1 Tools GUI (`EMAPSSN_Tools.py`)

- [ ] Launch Tools via the desktop launcher (`.desktop` / `EMAP-SSN Tools.app`) and verify splash → ready transition with no stray terminal window.
- [ ] Click across tabs and verify the right-hand **Script Description** embedded help panel (`QtWebEngine`) renders formatted Markdown, code blocks, and headings cleanly in both Light and Dark mode.
- [ ] Test the **BLAST+ 2.17.0 Download** button beside `BLASTP Directory` (downloads, checks SHA-256, runs `blastp -version`, fills the path automatically).
- [ ] Run a mini end-to-end pipeline from the GUI:
  - [ ] `Sanitize_Sequences` on a test FASTA → produces sanitized FASTA in `Input_Files/Sequence_Sets/`.
  - [ ] `Generate_Embeddings` (e.g., `esm2_t6_8m`) → produces `.h5` embedding database in `Embeddings/` using your accelerator (CUDA/ROCm/XPU/MPS) or CPU.
  - [ ] `Align_Similarity_Matrix` → produces `.h5` network in `Input_Files/Networks_EValues/`.
  - [ ] `Embedding_MSA` → produces MSA `.fasta` (and guide tree) in `Input_Files/Multiple_Alignments/`.
- [ ] Click **Export** beside **Save & Run** on a tool card (e.g., `Sanitize_Sequences`), verify the JSON is written under `Cache_Files/Exported_Settings/`, and execute it directly from a terminal:
  ```bash
  ./.venv/bin/python src/tools/Sanitize_Sequences.py Cache_Files/Exported_Settings/<exported_tool>.json
  ```
- [ ] Verify **Appearance & Language** controls:
  - [ ] Switch **Light**, **Dark**, and **System** appearance modes.
  - [ ] Toggle **High Contrast** mode on and off.
  - [ ] Cycle through all **8 Theme Colors** (`purple`, `blue`, `teal`, `green`, `orange`, `red`, `pink`, `black`) and verify buttons, switches, active tabs, and icons recolor smoothly.
  - [ ] Switch language to **`简体中文`**: confirm bundled `Noto Sans SC` renders crisply across Qt widgets and the QtWebEngine help panel with zero missing-glyph boxes, then switch back to English.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/sliders-horizontal-dark.svg"><img src="assets/icons/sliders-horizontal-light.svg" width="16" height="16" alt=""></picture> 3.2 Configuration GUI (`EMAPSSN_Config.py`)

- [ ] Launch Configuration via desktop launcher / `.app`, select a **Sequence Set** (`.fasta`) and **Network Edges** (`.h5`).
- [ ] Click the **`Layout Cache:`** folder button and confirm the cache folder opens in the native file manager.
- [ ] Test the **`Method:`** dropdown across **`SSN`**, **`UMAP`**, and **`PaCMAP`**, verifying method-specific parameters show/hide appropriately.
- [ ] Generate a **New Layout** and verify the **embedded Live Layout Generation Log** inside the bottom Tip Panel:
  - [ ] **No external terminal window** spawns during layout calculation.
  - [ ] Header bar updates live with stage, step, and RMSD progress.
  - [ ] **Copy** copies the log text to the system clipboard, **Return** toggles back to the Tip Panel (and the status pill toggles back to the live log), and **Stop** cleanly terminates a running layout job without orphan processes.
  - [ ] When a layout completes, Configuration refreshes its **Layout Cache Cards** and hands off directly to the Viewer (splash screen, no terminal).
- [ ] Verify **Layout Cache Cards** and asynchronous miniature network thumbnails render crisply for saved caches (generate at least 2–3 caches, e.g., SSN + UMAP + PaCMAP, so the list scrolls).
- [ ] Test the **resizable drag bar** below the Layout Cache Card list:
  - [ ] Drag downward to expand the card list cleanly.
  - [ ] Drag upward smoothly back down to compact height with **zero window shaking, height jitter, or layout bounce**.
  - [ ] **Double-click** the resize grip to reset to the default height (`248 px`).
  - [ ] Resize to a custom height, close Configuration, reopen it, and confirm the custom height persisted (`CONFIG_CACHE_CARD_LIST_HEIGHT` in `app_settings.json`).
- [ ] Verify **`(cache saved)`** physics profile & **amber override badges**:
  - [ ] Select an existing saved SSN cache card and check Tab 2: profile selector shows **`(cache saved)`**.
  - [ ] Modify one Tab 1 parameter (e.g., threshold / Top Edge %) and one Tab 2 parameter (e.g., `Spring K` or `Damping`): confirm compact **amber triangle-alert override badges** appear beside each modified field.
  - [ ] Restore the original value (or re-select the cache): confirm the amber badges clear.
- [ ] **Double-click a saved cache card** while Tab 1/Tab 2 overrides are present: confirm it resets any uncommitted overrides cleanly to the cache's saved provenance and launches the Viewer directly.
- [ ] Configure optional MSA, Embedding database, and Alignment Reference fields, then click **Consistency Check**: confirm the **4-input Consistency Check** table (Network vs FASTA, MSA, Embeddings, Reference) renders cleanly in the Tip Panel with clear status icons.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/globe-dark.svg"><img src="assets/icons/globe-light.svg" width="16" height="16" alt=""></picture> 3.3 Viewer GUI (`EMAPSSN_Viewer.py`)

- [ ] **OpenGL Canvas & Gestures:**
  - [ ] Smooth pan (drag), smooth wheel/pinch zoom centered on cursor, hover highlight + tooltip, click-select, shift/modifier multi-select, box-select, and interactive drag of selected nodes.
  - [ ] Pressing `Enter` opens the command line; pressing `Esc` closes it and returns focus to the canvas.
- [ ] **Tabbed Floating Session Card:**
  - [ ] On an **SSN** session, verify all 5 tabs: **`Session | Physics | Visual | Jobs | Info`**.
  - [ ] On a **UMAP** or **PaCMAP** session, verify the 4 manifold tabs: **`Session | Visual | Jobs | Info`** (no `Physics` tab) and test live **`Recompute Layout`**.
- [ ] **Live SSN Physics Simulation (`play`) & Controls:**
  - [ ] Start live simulation (`play` button or `play` command): verify smooth animation and the top-right fixed-width **`RMSD:`** readout.
  - [ ] Enable **`AUTO_DT`** and verify the secondary **`dt:`** live readout appears below `RMSD:` with zero widget reflow.
  - [ ] While playing, edit **`Spring K`**, **`Coulomb K`**, **`Coulomb Cutoff`**, and **`Damping`** live and confirm the simulation responds immediately.
  - [ ] Pin and drag selected nodes while playing, then stop simulation cleanly.
  - [ ] Test **`Repack`** and **`Reload Edges`** from the Session Card and confirm the canvas updates cleanly.
- [ ] **Session Card Profiles, Undo/Redo & Semantic Colors:**
  - [ ] Verify independent **Physics** and **Visual** Undo/Redo buttons inside their respective tabs.
  - [ ] Switch **`Saved Config`** profiles and click **`Save`**; confirm changes persist across Viewer restarts.
  - [ ] Test **`Default Node Color`** semantic tracking: style one subset with `style`, then change `Default Node Color` in the `Visual` tab — unstyled nodes adopt the new default color immediately while explicitly styled nodes keep their custom color.
- [ ] **Interactive Console Commands & Windows:**
  - [ ] Run and verify: `cluster`, `style`, `label`, `logo`, `print` (both `.png` and `.svg` in `Analysis_Results/Saved_Images/`), `save`, and `undo` / `redo`.
  - [ ] Open the **Console** window (bottom button beside Info): verify live timestamps, search/filter box, **Open log** (`temp/logs/viewer-*.log`), and the web-plugin launcher button row.
  - [ ] Open the **`Info`** tab inside the Session Card and confirm the command list and keyboard shortcuts render cleanly (showing `Cmd` on macOS and `Ctrl` on Linux).

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/layout-grid-dark.svg"><img src="assets/icons/layout-grid-light.svg" width="16" height="16" alt=""></picture> 3.4 All 5 Web Plugins (External Browser)

Launch each plugin from the Viewer command line (or Console button row) and verify both standalone UI behavior and live bidirectional synchronization with the desktop Viewer:

- [ ] **1. `Meta Data` (`meta`):**
  - [ ] Load an Excel/CSV file (e.g., `docs/metadata_template.xlsx` or a matching table).
  - [ ] Filter and sort rows in Tabulator, select a subset of rows, and confirm **SSN Viewer selection/highlighting updates live** (and selecting nodes in the Viewer syncs back to the table).
- [ ] **2. `Fold View` (`esmfold`):**
  - [ ] Load an existing `.pdb`/`.cif` or trigger a structure prediction.
  - [ ] Confirm bundled **Mol\*** 3D WebGL viewport renders cleanly in both Light and Dark mode with no console WebGL errors.
  - [ ] Switch **pLDDT** and custom coloring layers, hover/pin residues in the sequence strip, and confirm **SSN Viewer sync** highlights the corresponding node/residues.
- [ ] **3. `Agent Studio` (`agent`):**
  - [ ] Open page, confirm Studio Theme Light/Dark sync, live Viewer context banner, composer input, attachment controls, and settings modal open/close cleanly without console errors.
- [ ] **4. `MSA & DCA Studio` (`dca` / `msa`):**
  - [ ] Confirm MSA canvas loads and scrolls smoothly.
  - [ ] Test **Geneious-style zoom** (`Ctrl+Scroll` on Linux; `Cmd+Scroll`, `Ctrl+Scroll`, or trackpad pinch on macOS) and horizontal panning.
  - [ ] Compute **`mfDCA`** and switch to **`MI`**, inspect the coupling heatmap and ranked pairs list.
  - [ ] Click a residue pair in **Pair Inspector** and verify **painting/selection syncs directly onto the SSN Viewer**.
- [ ] **5. `Tree View` (`tree`):**
  - [ ] Open a threshold tree and upload a Newick/Nexus tree file.
  - [ ] Test persistent **Midpoint** and **Outgroup** rooting and verify the **root marker** renders cleanly and persists across layout switches.
  - [ ] Open the **Evolution** drawer and run **Fitch Parsimony (Instant)** plus **ML** models (**`ML (LG + G4)`**, **`ML (WAG + G4)`**, **`ML (JTT + G4)`**).
  - [ ] Switch across the **`Co-Evol`** and **`Site / Trait`** tabs, inspect results, and verify **bidirectional SSN Viewer selection and color sync**.

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/timer-dark.svg"><img src="assets/icons/timer-light.svg" width="16" height="16" alt=""></picture> 3.5 Headless CLI, MCP Server & Benchmark

#### Headless Layout-Cache Generator

Export a layout settings JSON from **Configuration GUI** (**New Layout → Export Layout Settings**), then run it headless from the project root:

```bash
./.venv/bin/python -u src/Layout_Cache_Generator.py Cache_Files/Exported_Settings/<exported_layout>.json
```

- [ ] Completes with exit code `0`, prints the saved `.h5` path, and opens **no GUI window**.

#### Local STDIO MCP Server Smoke Check (`src/EMAPSSN_MCP_Server.py`)

Verify the real STDIO JSON-RPC protocol channel using the managed `.venv`'s `mcp` SDK:

```bash
./.venv/bin/python -c '
import asyncio, os, sys
from pathlib import Path
from mcp import Client, StdioServerParameters

async def smoke():
    root = Path.cwd()
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(root / "src" / "EMAPSSN_MCP_Server.py")],
        cwd=root,
        env=dict(os.environ),
    )
    async with Client(params, read_timeout_seconds=30) as client:
        listed = await client.list_tools()
        names = [t.name for t in listed.tools]
        print("Registered MCP tools:", names)
        assert names == ["emapssn_pipeline", "emapssn_viewer_data", "emapssn_viewer_control"]
        catalog = await client.call_tool("emapssn_pipeline", {"action": "list_tools", "arguments": {}})
        assert not catalog.is_error
        print("Pipeline tools:", len(catalog.structured_content["tools"]))
        hw = await client.call_tool("emapssn_pipeline", {"action": "get_compute_capabilities", "arguments": {}})
        assert not hw.is_error
        print("Compute capabilities status:", hw.structured_content["status"])
        help_res = await client.call_tool("emapssn_pipeline", {"action": "help", "arguments": {}})
        assert not help_res.is_error
        print("STDIO MCP smoke check: OK")

asyncio.run(smoke())
'
```

- [ ] Prints all 3 registered tools (`emapssn_pipeline`, `emapssn_viewer_data`, `emapssn_viewer_control`), `Pipeline tools: 16`, a valid `Compute capabilities status`, and `STDIO MCP smoke check: OK`.

#### Benchmark Suite (`src/resources/benchmark/Run_Benchmark.py`)

Start with a fast multi-stage subset (Sanitize, Embeddings, Alignment, SSN, UMAP, PaCMAP), then run the full 11-stage benchmark (requires ~1 GB free disk space and ~30 MB download for `esm2_t6_8m` on first run):

```bash
# Fast staged check (stages 1, 2, 3, 4, 5, 11)
./.venv/bin/python -u src/resources/benchmark/Run_Benchmark.py --stages 1,2,3,4,5,11

# Full 11-stage benchmark (stage 10 runs BLAST if blastp is on PATH or in a standard install folder)
./.venv/bin/python -u src/resources/benchmark/Run_Benchmark.py
```

- [ ] Exits `0` and writes both `Benchmark_Report_<date>_<time>.txt` and `Benchmark_Report_<date>_<time>.json` in `src/resources/benchmark/` with `temp/` cleaned up automatically on completion.

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/file-text-dark.svg"><img src="assets/icons/file-text-light.svg" width="16" height="16" alt=""></picture> Part 4 — Pass/Fail Sign-Off Matrix & Diagnostic Collection

### Pass/Fail Sign-Off Matrix

Copy and track your verification results across each target environment (`PASS`, `FAIL`, `N/A`, or `ISSUE #`):

| Subsystem | Linux (X11) | Linux (Wayland / XWayland) | macOS (Apple Silicon `arm64`) | Notes |
| --- | :---: | :---: | :---: | --- |
| Host preflight & system libraries | `[ ]` | `[ ]` | `[ ]` | |
| `./install.sh` launchers (`.desktop` / `.app`) | `[ ]` | `[ ]` | `[ ]` | |
| `.venv` Python 3.13 + `Install_Dependencies.py --check-only` | `[ ]` | `[ ]` | `[ ]` | |
| Accelerator validation (CUDA / ROCm / XPU / MPS / CPU) | `[ ]` | `[ ]` | `[ ]` | |
| `run_sections.py --all --skip fold_webgl` (offscreen) | `[ ]` | `[ ]` | `[ ]` | |
| `run_sections.py fold_webgl` (live display) | `[ ]` | `[ ]` | `[ ]` | |
| Desktop Probe (`timeline` + `contact-sheet.html`) | `[ ]` | `[ ]` | `[ ]` | |
| Repo checks (Translations, Icons, Docs) | `[ ]` | `[ ]` | `[ ]` | |
| Splash screen, taskbar/Dock name & single-instance | `[ ]` | `[ ]` | `[ ]` | |
| Tools GUI, QtWebEngine help, BLAST+ download, i18n/themes | `[ ]` | `[ ]` | `[ ]` | |
| Config GUI: Cache Cards, resize bar, double-click, live log | `[ ]` | `[ ]` | `[ ]` | |
| Config GUI: `(cache saved)`, override badges, 4-input check | `[ ]` | `[ ]` | `[ ]` | |
| Viewer GUI: OpenGL, HiDPI/Retina, shortcuts, Session Card | `[ ]` | `[ ]` | `[ ]` | |
| Viewer GUI: Live `play`, `AUTO_DT`, `Repack`, UMAP/PaCMAP | `[ ]` | `[ ]` | `[ ]` | |
| Web Plugins: `Meta Data` & `Fold View` (Mol\*) | `[ ]` | `[ ]` | `[ ]` | |
| Web Plugins: `Agent`, `MSA & DCA Studio`, `Tree View` | `[ ]` | `[ ]` | `[ ]` | |
| Headless `Layout_Cache_Generator.py` | `[ ]` | `[ ]` | `[ ]` | |
| STDIO `EMAPSSN_MCP_Server.py` smoke check | `[ ]` | `[ ]` | `[ ]` | |
| `Run_Benchmark.py` report | `[ ]` | `[ ]` | `[ ]` | |

---

### <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icons/triangle-alert-dark.svg"><img src="assets/icons/triangle-alert-light.svg" width="16" height="16" alt=""></picture> Diagnostic Bundle Collection (If Any Step Fails)

Run this copy-pasteable Bash snippet from the `EMAP-SSN` project root on either Linux or macOS to bundle host metadata, GPU/OpenGL details, backend state, and recent application logs into a single timestamped report inside `temp/` (which is git-ignored):

```bash
mkdir -p temp
DIAG_FILE="temp/emapssn_diag_$(uname -s)_$(uname -m)_$(date +%Y%m%d_%H%M%S).txt"
{
  echo "=== EMAP-SSN Diagnostic Report ==="
  date -u
  echo "PWD: $(pwd)"
  git rev-parse --short HEAD 2>/dev/null || true
  git status -sb 2>/dev/null || true

  echo ""
  echo "=== System ==="
  uname -a
  if [ "$(uname -s)" = "Darwin" ]; then
    sw_vers
    echo "proc_translated=$(sysctl -n sysctl.proc_translated 2>/dev/null || echo unknown)"
    sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null || true
    system_profiler SPDisplaysDataType 2>/dev/null || true
  else
    cat /etc/os-release 2>/dev/null || true
    ldd --version 2>/dev/null | head -n 1 || true
    echo "XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-unset} DISPLAY=${DISPLAY:-unset} WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset} QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-unset}"
    command -v glxinfo >/dev/null && glxinfo -B 2>/dev/null || true
    command -v lspci >/dev/null && lspci -Dnnk | grep -Ei -A3 'vga|3d|display|processing accelerators' || true
    command -v nvidia-smi >/dev/null && nvidia-smi 2>/dev/null || true
    command -v rocminfo >/dev/null && rocminfo 2>/dev/null | grep -Ei 'Marketing Name|Name:\s+gfx' | head -n 20 || true
    ls -l /dev/kfd /dev/dri/renderD* 2>/dev/null || true
    groups
  fi

  echo ""
  echo "=== Managed Environment ==="
  if [ -x ".venv/bin/python" ]; then
    ./.venv/bin/python --version
    ./.venv/bin/python src/Detect_GPU.py --json 2>&1 || true
    echo ""
    echo "--- .venv/ssn_backend.json ---"
    cat .venv/ssn_backend.json 2>/dev/null || echo "(missing)"
    echo ""
    echo "--- .venv/ssn_esm_stack.json ---"
    cat .venv/ssn_esm_stack.json 2>/dev/null || echo "(missing)"
    echo ""
    echo "--- Install_Dependencies.py --check-only ---"
    UV_BIN=$(command -v uv || ([ -x "$HOME/.local/bin/uv" ] && echo "$HOME/.local/bin/uv") || echo "")
    if [ -n "$UV_BIN" ]; then
      ./.venv/bin/python src/Install_Dependencies.py --check-only --uv-executable "$UV_BIN" --venv .venv 2>&1 || true
    else
      ./.venv/bin/python src/Install_Dependencies.py --check-only --venv .venv 2>&1 || true
    fi
  else
    echo ".venv/bin/python is missing"
  fi

  echo ""
  echo "=== Recent temp/logs/*.log (last 80 lines of 5 newest logs) ==="
  for log in $(ls -1t temp/logs/*.log 2>/dev/null | head -n 5); do
    echo "----- $log -----"
    tail -n 80 "$log"
  done
} > "$DIAG_FILE"
echo "Diagnostic bundle written to: $DIAG_FILE"
```

> [!TIP]
> Window logs under `temp/logs/` automatically redact API keys and tokens via `src/utilities/Console_Capture.py`, and `temp/desktop_probe/` redacts secrets as well — still give the generated diagnostic file a quick review before sharing it in an issue or pull request.
