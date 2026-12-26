"""Locate and import the pinned third-party Birkhoff implementation."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import torch

from masq.models.types import ConfigError

UPSTREAM_REPOSITORY = "https://github.com/Juntongkuki/Birkhoff-Model-Compression"
UPSTREAM_COMMIT = "f397b386e11f448dfbb5fd16c152856c1f35a61f"
UPSTREAM_ROOT = Path(
    os.environ.get(
        "CAMP_BIRKHOFF_UPSTREAM",
        Path(__file__).resolve().parents[2]
        / "external"
        / "Birkhoff-Model-Compression",
    )
)
_UPSTREAM_MODULES = None
_UPSTREAM_LOCK = threading.Lock()
_UPSTREAM_PACKAGE = "masq._birkhoff_upstream"


class _PinnedSourceLoader(importlib.machinery.SourceFileLoader):
    """Isolate upstream imports and remove its unused plotting side effect."""

    def get_source(self, fullname: str) -> str:
        source = super().get_source(fullname)
        source = source.replace("from utils.", f"from {_UPSTREAM_PACKAGE}.")
        for line in (
            "import matplotlib.pyplot as plt\n",
            "from matplotlib.patches import Circle\n",
            "import matplotlib.patches as patches\n",
            "    plt.clf()\n",
        ):
            source = source.replace(line, "")
        return source

    def get_code(self, fullname: str):
        # Bypass upstream __pycache__: cached code would retain ``utils.*``.
        return compile(self.get_source(fullname), self.path, "exec")


def _restore_from_uint8_tensor_chunked(uint8_arr, bits_per_int, pad):
    """Match upstream bit unpacking without its full-size int64 temporaries."""
    bits_per_int = int(bits_per_int)
    pad = int(pad)
    value_count = (uint8_arr.numel() * 8 - pad) // bits_per_int
    chunk_values = 1 << 20
    restored_chunks = []
    for start in range(0, value_count, chunk_values):
        end = min(start + chunk_values, value_count)
        first_bit = start * bits_per_int + pad
        last_bit = end * bits_per_int + pad
        first_byte = first_bit // 8
        last_byte = (last_bit + 7) // 8
        packed = uint8_arr[first_byte:last_byte]
        bits = torch.bitwise_right_shift(
            packed.unsqueeze(-1),
            torch.arange(7, -1, -1, device=packed.device),
        ) & 1
        bits = bits.flatten()[first_bit - first_byte * 8 : last_bit - first_byte * 8]
        bits = bits.view(-1, bits_per_int)
        shifts = torch.arange(bits_per_int - 1, -1, -1, device=bits.device)
        restored_chunks.append((bits << shifts).sum(dim=1))
    restored_arr = torch.cat(restored_chunks)
    max_value = restored_arr.int().max().item()
    if max_value <= 255:
        dtype = torch.uint8
    elif max_value <= 65535:
        dtype = torch.uint16
    elif max_value <= 4294967295:
        dtype = torch.uint32
    else:
        dtype = torch.uint64
    return restored_arr.to(dtype)


def verify_upstream_commit(root: Path = UPSTREAM_ROOT) -> None:
    """Verify a git checkout of upstream matches `UPSTREAM_COMMIT`.

    Source archives without `.git` cannot be checked locally; their artifact
    manifest still records `UPSTREAM_COMMIT` for provenance auditing.
    """
    if not (root / ".git").exists():
        return
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0:
        raise ConfigError(f"cannot read Birkhoff upstream git commit in {root}")
    actual = result.stdout.strip()
    if actual != UPSTREAM_COMMIT:
        raise ConfigError(
            f"Birkhoff upstream checkout is {actual}, expected pinned commit "
            f"{UPSTREAM_COMMIT}; run: git -C {root} checkout {UPSTREAM_COMMIT}"
        )


def upstream_modules() -> tuple[types.ModuleType, ...]:
    """Load pinned sources under a private package, leaving ``utils`` untouched."""
    global _UPSTREAM_MODULES
    if _UPSTREAM_MODULES is not None:
        return _UPSTREAM_MODULES
    with _UPSTREAM_LOCK:
        if _UPSTREAM_MODULES is not None:
            return _UPSTREAM_MODULES
        verify_upstream_commit(UPSTREAM_ROOT)
        utils_root = UPSTREAM_ROOT / "utils"
        required = utils_root / "model_encode.py"
        if not required.is_file():
            raise FileNotFoundError(
                f"Birkhoff upstream source is missing: {required}\n"
                f"Clone {UPSTREAM_REPOSITORY} into {UPSTREAM_ROOT} and check out "
                f"{UPSTREAM_COMMIT}."
            )
        package = sys.modules.get(_UPSTREAM_PACKAGE)
        if package is None:
            package = types.ModuleType(_UPSTREAM_PACKAGE)
            package.__path__ = [str(utils_root)]
            package.__package__ = _UPSTREAM_PACKAGE
            sys.modules[_UPSTREAM_PACKAGE] = package

        modules = []
        for name in (
            "model_encode",
            "model_decode",
            "model_hyperload",
            "model_hyperload_v2",
        ):
            fullname = f"{_UPSTREAM_PACKAGE}.{name}"
            if fullname in sys.modules:
                modules.append(sys.modules[fullname])
                continue
            loader = _PinnedSourceLoader(fullname, str(utils_root / f"{name}.py"))
            spec = importlib.util.spec_from_loader(fullname, loader)
            module = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = module
            try:
                loader.exec_module(module)
            except BaseException:
                del sys.modules[fullname]
                raise
            modules.append(module)
        modules = tuple(modules)

        for module in modules:
            module_root = Path(module.__file__ or "").resolve()
            if UPSTREAM_ROOT.resolve() not in module_root.parents:
                raise ImportError(
                    f"module resolved outside the pinned upstream: {module_root}"
                )
        modules[1].restore_from_uint8_tensor = _restore_from_uint8_tensor_chunked
        _UPSTREAM_MODULES = modules
        return modules
