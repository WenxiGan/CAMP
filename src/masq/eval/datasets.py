"""Dataset loading with enforced split separation (ARCHITECTURE.md §6).

Datasets are registered in `data/registry.yaml` and stored one JSONL per
split at `data/<split>/<name>.jsonl` — the search/test separation is
physical (AGENTS.md §4 principle 4). The loader refuses ambiguous splits,
unknown datasets, missing files, and checksum mismatches.

`load_tasks` is the seam consumed by the eval harness; the default
`synthetic` fixtures back mock development. Curating real task sets is
experiment work.

`test_v2` is the held-out split. The loader accepts it for the explicit final
entry point, but the search Evaluator refuses every split except "search".
`data/heldout_status.yaml` records held-out touch status.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml

from masq.agents import Task

SPLITS = ("search", "test", "test_v2")
DATASET_VERSION = "synthetic-v0"  # version of the default fixture dataset
DEFAULT_DATA_ROOT = Path(__file__).parents[3] / "data"
DEFAULT_REGISTRY_PATH = DEFAULT_DATA_ROOT / "registry.yaml"
DEFAULT_HELDOUT_STATUS_PATH = DEFAULT_DATA_ROOT / "heldout_status.yaml"

Split = Literal["search", "test", "test_v2"]


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(
            f"ambiguous or unknown split {split!r}; must be one of {SPLITS}"
        )


def load_dataset(
    name: str,
    split: Split,
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> list[Task]:
    """Load a registered dataset's split as tasks.

    Raises ValueError on ambiguous split or checksum mismatch, KeyError on
    unknown dataset, FileNotFoundError on a missing split file.
    """
    _check_split(split)
    raw = yaml.safe_load(Path(registry_path).read_text()) or {}
    datasets = raw.get("datasets", {})
    if name not in datasets:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(datasets)}"
        )
    entry = datasets[name]

    path = Path(data_root) / split / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"dataset {name!r} split {split!r}: {path}")

    expected = (entry.get("checksums") or {}).get(split)
    if expected:
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"checksum mismatch for {path}: {actual} != {expected}"
            )

    tasks = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tasks.append(
                Task(
                    id=str(row["id"]),
                    prompt=str(row["prompt"]),
                    answer=str(row.get("answer", "")),
                    nature=str(row.get("nature", "")),
                )
            )
    return tasks


def heldout_status(
    name: str, *, status_path: str | Path = DEFAULT_HELDOUT_STATUS_PATH
) -> str:
    """The recorded touch status of a held-out split (AGENTS.md §11.1).

    Returns "untouched" or "touched:<date>:<run_id>" from
    `data/heldout_status.yaml`; raises KeyError on an unregistered split.
    """
    raw = yaml.safe_load(Path(status_path).read_text()) or {}
    splits = raw.get("splits", {})
    if name not in splits:
        raise KeyError(
            f"unregistered held-out split {name!r}; registered: {sorted(splits)}"
        )
    return str(splits[name].get("status", ""))


def dataset_version_of(
    name: str, *, registry_path: str | Path = DEFAULT_REGISTRY_PATH
) -> str:
    """The registered version string of a dataset (run-record field)."""
    raw = yaml.safe_load(Path(registry_path).read_text()) or {}
    datasets = raw.get("datasets", {})
    if name not in datasets:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(datasets)}"
        )
    return str(datasets[name].get("version", "unknown"))


def load_tasks(
    split: Split,
    n_tasks: int | None = None,
    *,
    dataset: str = "synthetic",
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> list[Task]:
    """Load up to `n_tasks` tasks from a dataset split (None = all)."""
    tasks = load_dataset(
        dataset, split, registry_path=registry_path, data_root=data_root
    )
    return tasks if n_tasks is None else tasks[:n_tasks]
