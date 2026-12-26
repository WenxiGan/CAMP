"""Final validation: top-3 x 5-new-seed paired re-evaluation.

Interface: ARCHITECTURE.md §3.9; rules: method doc §2.4. The re-eval
score is the only champion criterion (winner's-curse defense); the new
seeds are paired across finalists and disjoint from the search eval
seeds (iron rule); every evaluation charges the arm's BudgetLedger
(validate phase).
"""

from masq.validate.validation import (
    NEW_EVAL_SEEDS_DEFAULT,
    FinalistResult,
    ValidationResult,
    validate_finalists,
)

__all__ = [
    "NEW_EVAL_SEEDS_DEFAULT",
    "FinalistResult",
    "ValidationResult",
    "validate_finalists",
]
