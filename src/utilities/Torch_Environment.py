# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""PyTorch settings that must be in the environment before ``import torch``.

PyTorch 2.14 on Linux with CUDA hands a batched outer product (``torch.bmm`` of
the shapes (B, M, 1) and (B, 1, N)) to a kernel written in Triton. Triton builds
a helper from C source when it is first used, so that one product needs gcc or
clang on the computer, and without one it fails with "Failed to find C compiler".
A default Ubuntu desktop has neither. The rotary position embedding of ESM-2
makes such a product for every batch.

``TORCH_DISABLE_NATIVE_JIT=1`` keeps PyTorch on its own kernels, as before 2.14.
PyTorch reads it once, while it is being imported. It is set on every computer,
with or without a compiler, so embeddings take the same path everywhere.

This module imports no torch itself.
"""

from __future__ import annotations

import os


NATIVE_JIT_SWITCH = "TORCH_DISABLE_NATIVE_JIT"


def keep_builtin_kernels(environment=None) -> None:
    """Keep PyTorch on its own kernels; a value the user already set is kept.

    Call it before the process's first torch import. Child processes inherit it.
    """
    environment = os.environ if environment is None else environment
    environment.setdefault(NATIVE_JIT_SWITCH, "1")
