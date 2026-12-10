"""Run through run.sh on A800; resolve build tools without importing Torch."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


class LauncherTests(unittest.TestCase):
    def test_selected_python_and_existing_build_tools_keep_the_declared_priority(self):
        selected = Path("/data/conda_envs/minhao/dflash_specforge_20261022")
        toolchain = Path("/data/conda_envs/minhao/dflash_tree_qualification_v2")
        cuda = Path("/usr/local/cuda")
        wrapper = Path(__file__).resolve().parents[1] / "run.sh"
        expected_prefix = [str(cuda / "bin"), str(selected / "bin"), str(toolchain / "bin")]
        self.assertEqual(os.environ["PATH"].split(os.pathsep)[:3], expected_prefix)
        self.assertEqual(Path(sys.executable), selected / "bin/python")
        self.assertEqual(Path(sys.prefix), selected)
        self.assertEqual(os.environ["CUDA_HOME"], str(cuda))
        self.assertEqual(os.environ["CUDA_PATH"], str(cuda))
        self.assertEqual(os.environ["NVCC_CCBIN"], os.environ["CXX"])
        self.assertEqual(os.environ["SGLANG_JIT_CACHE_DIR"],
                         "/data/sources/minhao/.cache/sglang/jit")
        self.assertIn(f'exec {selected}/bin/python "$@"', wrapper.read_text())
        tools = {
            "python": selected / "bin/python",
            "ninja": toolchain / "bin/ninja",
            "nvcc": cuda / "bin/nvcc",
            os.environ["CC"]: toolchain / "bin/x86_64-conda-linux-gnu-gcc",
            os.environ["CXX"]: toolchain / "bin/x86_64-conda-linux-gnu-g++",
        }
        self.assertEqual(os.environ["CC"], str(toolchain / "bin/x86_64-conda-linux-gnu-gcc"))
        self.assertEqual(os.environ["CXX"], str(toolchain / "bin/x86_64-conda-linux-gnu-g++"))
        for name, expected in tools.items():
            with self.subTest(tool=name):
                self.assertEqual(shutil.which(name), str(expected))
                checked = subprocess.run([str(expected), "--version"], text=True,
                                         capture_output=True, timeout=15, check=False)
                self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)


if __name__ == "__main__":
    unittest.main()
