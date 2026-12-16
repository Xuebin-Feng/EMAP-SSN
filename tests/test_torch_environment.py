# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""PyTorch's batched outer product must not need a C compiler (utilities/Torch_Environment.py)."""

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from utilities import Torch_Environment

SWITCH = Torch_Environment.NATIVE_JIT_SWITCH


def run_python(code, **changes):
    """Run code in a new process with src/ as its folder; a change of None removes the variable."""
    environment = {key: value for key, value in os.environ.items() if key != SWITCH}
    for key, value in changes.items():
        environment.pop(key, None)
        if value is not None:
            environment[key] = value
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=SRC_DIR, env=environment,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)


class TorchEnvironmentTests(unittest.TestCase):
    def test_the_switch_is_set_and_a_value_the_user_set_is_kept(self):
        environment = {}
        Torch_Environment.keep_builtin_kernels(environment)
        self.assertEqual(environment, {SWITCH: "1"})
        environment = {SWITCH: "0"}
        Torch_Environment.keep_builtin_kernels(environment)
        self.assertEqual(environment, {SWITCH: "0"})

    def test_a_tools_first_import_sets_the_switch_before_torch_is_loaded(self):
        result = run_python(f"""
            import os, sys
            from tools import _bootstrap
            print(os.environ.get("{SWITCH}"), "torch" in sys.modules)
        """)
        self.assertEqual(result.stdout.split(), ["1", "False"], result.stderr)

    def test_every_tool_imports_the_bootstrap_before_anything_that_can_load_torch(self):
        checked = 0
        for path in sorted((SRC_DIR / "tools").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                       and node.col_offset == 0 or isinstance(node, ast.Try) and node.col_offset == 0]
            imports.sort(key=lambda node: node.lineno)
            local = ("torch", "utilities", "tools", "Embedding_Alignment_Engine", "Layout_Engine_SSN")
            first = None
            for node in imports:
                if isinstance(node, ast.Try):
                    first = "_bootstrap" if "_bootstrap" in ast.unparse(node) else None
                else:
                    names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                    first = next((name for name in names if name.split(".")[0] in local), None)
                if first:
                    break
            if first is None or path.name.startswith("_"):
                continue
            with self.subTest(tool=path.name):
                self.assertEqual(first, "_bootstrap")
                checked += 1
        self.assertGreaterEqual(checked, 10)

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_the_outer_product_runs_on_the_card_without_a_compiler(self):
        # PATH and CC name no compiler, and Triton's cache is empty: a helper built earlier would hide the fault.
        with tempfile.TemporaryDirectory() as empty:
            result = run_python("""
                from tools import _bootstrap
                import torch
                a = torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3, 1)
                b = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 1, 4)
                print(torch.equal(torch.bmm(a, b), a * b))
            """, PATH=empty, CC=None, TRITON_CACHE_DIR=empty)
        self.assertEqual(result.stdout.strip(), "True", result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
