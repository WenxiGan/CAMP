"""Experiment-cell config: one YAML = one matrix cell = one arm.

Interface: ARCHITECTURE.md §3.7 (fields) + §4 (YAML schema). Every arm
declares its held-out split registration (`heldout_split`) BEFORE any
run — AGENTS.md §11.1 discipline 1 — and `from_yaml` cross-checks the
declaration against `data/heldout_status.yaml` (the single source of
truth for held-out facts): a declaration that lags the facts is refused.

Search/eval separation: this package never imports the eval package, so the
status file is read here directly; the eval-side helper `heldout_status`
(`eval/datasets.py`) reads the same file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from masq.models import ConfigError
from masq.search.kernels import KERNEL_NAMES

BUNDLE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HELDOUT_STATUS_PATH = BUNDLE_ROOT / "data" / "heldout_status.yaml"

_UNTOUCHED = "untouched"
_TOUCHED_PREFIX = "touched:"  # "touched:<date>:<run_id>"


@dataclass(frozen=True)
class HeldoutRegistration:
    """Held-out split registration declared by an experiment YAML.

    `status` is "untouched" or "touched:<date>:<run_id>" and must match
    `data/heldout_status.yaml` exactly (enforced by `ArmConfig.from_yaml`).
    """

    name: str  # e.g. "test_v2"
    status: str  # "untouched" | "touched:<date>:<run_id>"

    def __post_init__(self) -> None:
        if self.status != _UNTOUCHED and not self.status.startswith(
            _TOUCHED_PREFIX
        ):
            raise ConfigError(
                f"held-out status must be 'untouched' or "
                f"'touched:<date>:<run_id>', got {self.status!r}"
            )


@dataclass(frozen=True)
class ArmConfig:
    """One experiment cell: every component switch of one arm (§3.7).

    `heldout_split` has no legal default: constructing an arm without a
    held-out registration raises ConfigError (discipline 1). `rho` and
    `budget_gb` are mutually exclusive difficulty parameters for the M4
    gate. `machine_id` is filled by the runner (one-arm-one-machine).
    """

    system: str
    heldout_split: HeldoutRegistration | None = None  # None is rejected
    kernel: str = "rank_mlp"
    screen: None = None
    gate_on: bool = True
    rho: float | None = None
    budget_gb: float | None = None
    physical_vram_table: str | None = None
    # One registry override applies to both search and validation.
    registry_path: str | None = None
    budget_evals: int = 4000
    search_seeds: tuple[int, ...] = (0, 1, 2)
    eval_seeds: tuple[int, ...] = (1, 2, 3)
    validation_seeds: tuple[int, ...] | None = None
    n_tasks: int = 50
    datasets: tuple[str, ...] = ("gsm8k", "arithchain")
    machine_id: str = ""
    dedup: bool = True
    # A foreign cache hit skips GPU work but still charges one logical
    # evaluation. Own-checkpoint resume replays remain free.
    charge_foreign_cache_hits: bool = False

    def __post_init__(self) -> None:
        if self.heldout_split is None:
            raise ConfigError(
                "heldout_split registration is required (AGENTS.md §11.1): "
                "an arm never runs without registering its held-out split"
            )
        if self.kernel not in KERNEL_NAMES:
            raise ConfigError(
                f"unknown kernel {self.kernel!r}; choose from {KERNEL_NAMES}"
            )
        if self.kernel.startswith("rank_") and not self.gate_on:
            raise ConfigError(
                f"kernel {self.kernel!r} requires gate_on=true"
            )
        if self.rho is not None and self.budget_gb is not None:
            raise ConfigError(
                "rho and budget_gb are mutually exclusive; set exactly one"
            )
        if self.physical_vram_table is not None and (
            not self.gate_on or self.budget_gb is None
        ):
            raise ConfigError(
                "physical_vram_table requires gate_on=true and absolute budget_gb"
            )
        if self.registry_path is not None and not Path(self.registry_path).is_file():
            raise ConfigError(
                f"registry_path {self.registry_path!r} does not exist"
            )
        if self.physical_vram_table is not None and not Path(
            self.physical_vram_table
        ).is_file():
            raise ConfigError(
                f"physical_vram_table {self.physical_vram_table!r} does not exist"
            )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        heldout_status_path: str | Path = DEFAULT_HELDOUT_STATUS_PATH,
    ) -> ArmConfig:
        """Load one experiment cell (ARCHITECTURE.md §4 schema).

        Raises ConfigError on a missing/null heldout_split block, an
        unknown kernel, rho+budget_gb both set, a non-null screen block,
        or a held-out declaration inconsistent with `heldout_status_path`.
        Relative `registry_path` and `physical_vram_table` entries resolve
        against the bundle root, independent of the caller's cwd.
        """
        path = Path(path)
        raw = yaml.safe_load(path.read_text())
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping (one matrix cell)")
        if not raw.get("system"):
            raise ConfigError(f"{path}: 'system' is required")
        if "heldout_split" not in raw or raw["heldout_split"] is None:
            raise ConfigError(
                f"{path}: 'heldout_split' registration block is required "
                "(AGENTS.md §11.1)"
            )

        heldout = _parse_heldout(raw["heldout_split"], path)
        cfg = cls(
            system=str(raw["system"]),
            heldout_split=heldout,
            kernel=str(raw.get("kernel", "rank_mlp")),
            screen=_parse_screen(raw.get("screen"), path),
            gate_on=bool(raw.get("gate_on", True)),
            rho=_optional_float(raw.get("rho"), "rho", path),
            budget_gb=_optional_float(raw.get("budget_gb"), "budget_gb", path),
            physical_vram_table=_bundle_relative_path(
                raw.get("physical_vram_table")
            ),
            registry_path=_bundle_relative_path(raw.get("registry_path")),
            budget_evals=int(raw.get("budget_evals", 4000)),
            search_seeds=_int_tuple(raw.get("search_seeds", (0, 1, 2))),
            eval_seeds=_int_tuple(raw.get("eval_seeds", (1, 2, 3))),
            validation_seeds=(
                _int_tuple(raw["validation_seeds"])
                if raw.get("validation_seeds") is not None
                else None
            ),
            n_tasks=int(raw.get("n_tasks", 50)),
            datasets=tuple(
                str(d) for d in raw.get("datasets", ("gsm8k", "arithchain"))
            ),
            machine_id=str(raw.get("machine_id", "")),
            dedup=_optional_bool(raw.get("dedup", True), "dedup", path),
            charge_foreign_cache_hits=_optional_bool(
                raw.get("charge_foreign_cache_hits", False),
                "charge_foreign_cache_hits",
                path,
            ),
        )
        _check_heldout_consistency(heldout, heldout_status_path, path)
        return cfg


def _bundle_relative_path(value: object) -> str | None:
    if value is None:
        return None
    path = Path(str(value))
    return str(path if path.is_absolute() else BUNDLE_ROOT / path)


def _optional_float(value: object, field: str, path: Path) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: {field} must be a number, got {value!r}")
    return float(value)


def _optional_bool(value: object, field: str, path: Path) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path}: {field} must be a boolean, got {value!r}")
    return value


def _int_tuple(value: object) -> tuple[int, ...]:
    return tuple(int(v) for v in value)  # type: ignore[union-attr]


def _parse_heldout(raw: object, path: Path) -> HeldoutRegistration:
    if not isinstance(raw, dict) or not raw.get("name") or not raw.get("status"):
        raise ConfigError(
            f"{path}: 'heldout_split' must map {{name, status}}, got {raw!r}"
        )
    return HeldoutRegistration(name=str(raw["name"]), status=str(raw["status"]))


def _parse_screen(raw: object, path: Path) -> None:
    """This focused bundle does not include the optional screening stage."""
    if raw is not None:
        raise ConfigError(f"{path}: this bundle supports only screen: null")
    return None


def _registered_statuses(status_path: str | Path) -> dict[str, str]:
    raw = yaml.safe_load(Path(status_path).read_text()) or {}
    return {
        str(name): str(entry.get("status", ""))
        for name, entry in (raw.get("splits") or {}).items()
    }


def _check_heldout_consistency(
    heldout: HeldoutRegistration, status_path: str | Path, path: Path
) -> None:
    """Refuse a declaration that lags the recorded held-out facts."""
    registered = _registered_statuses(status_path)
    if heldout.name not in registered:
        raise ConfigError(
            f"{path}: held-out split {heldout.name!r} is not registered in "
            f"{status_path} (registered: {sorted(registered)})"
        )
    actual = registered[heldout.name]
    if actual != heldout.status:
        raise ConfigError(
            f"{path}: declared held-out status {heldout.status!r} lags the "
            f"recorded fact {actual!r} in {status_path} (AGENTS.md §11.1)"
        )
