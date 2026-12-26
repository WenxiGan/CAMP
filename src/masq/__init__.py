"""Public API for the CAMP reproduction bundle."""

from masq.agents import Task, Trace, load_dependency_graph
from masq.api import run_arm
from masq.eval import BudgetLedger, evaluate
from masq.models import (
    ConfigError,
    ModelRegistry,
    PrecisionConfig,
    estimate_vram_gb,
    validate_config,
)
from masq.pipeline import PipelineResult, run_task
from masq.search.arm_config import ArmConfig
from masq.search.loop import ArmResult

__version__ = "1.0.0"

__all__ = [
    "ArmConfig",
    "ArmResult",
    "BudgetLedger",
    "ConfigError",
    "ModelRegistry",
    "PipelineResult",
    "PrecisionConfig",
    "Task",
    "Trace",
    "__version__",
    "estimate_vram_gb",
    "evaluate",
    "load_dependency_graph",
    "run_arm",
    "run_task",
    "validate_config",
]
