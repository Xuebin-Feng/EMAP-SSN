# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Where the compiled GPU kernels of the layout and the alignment are kept.

Apart from Layout_GPU_Kernels so a program that must not load PyTorch, such as
the benchmark's own process, can find the folder too. This module imports no
torch itself.
"""

from __future__ import annotations

import os
import sys


CACHE_ENVIRONMENT_VARIABLE = "SSN_LAYOUT_GPU_KERNEL_CACHE"
OFF_VALUES = {"0", "off", "false", "no"}


def kernel_cache_folder(platform=None):
    """The per-user folder for compiled kernels, or None when caching is off."""
    configured = os.environ.get(CACHE_ENVIRONMENT_VARIABLE)
    if configured is not None and configured.strip():
        return None if configured.strip().lower() in OFF_VALUES else configured
    platform = sys.platform if platform is None else platform
    home = os.path.expanduser("~")
    if platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        return os.path.join(base, "EMAP-SSN", "gpu_kernels")
    if platform == "darwin":
        return os.path.join(home, "Library", "Caches", "EMAP-SSN", "gpu_kernels")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(home, ".cache")
    return os.path.join(base, "emap-ssn", "gpu_kernels")
