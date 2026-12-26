"""Preference-ranking surrogate with Softmax candidate sampling.

The MLP and optional boosted-tree backends are regressors over normalized
preference labels, not accuracy predictors. Labels come from the feasible-
first, score-descending, memory-violation tie-broken order used by CAMP.

Ask/tell is sequential and every random draw comes from one seeded NumPy
generator, making checkpoint replay deterministic. Raw trial scores are never
modified. Gate-vetoed proposals are retained only for deduplication: they do
not count toward random startup and never enter the regression design matrix.
The outer gate already guarantees that scored samples are feasible.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from masq.models import Tier
from masq.search.kernels.base import ProposalsExhausted, Trial

N_STARTUP_TRIALS = 10
"""Random warm-up phase; also the minimum sample count to fit."""

N_CANDIDATES = 64
"""Hybrid candidate pool size per surrogate round."""

MUTANT_COUNT = N_CANDIDATES // 2
"""Half the pool mutates the current Top-3 historical best configs."""

SOFTMAX_TAU = 0.15
"""Sampling temperature over predicted preference scores."""

Key = tuple[tuple[str, Tier], ...]
"""Canonical hashable assignment form (same as dedup.py's `_key`)."""

ConstraintFn = Callable[[dict[str, Tier]], float]
"""Assignment -> feasibility violation mu (> 0 means infeasible)."""

_SAMPLE_CAP = 1 << 20
"""Upper bound of candidate-generation attempts before declaring the
unevaluated space exhausted (raises ProposalsExhausted — a normal
trajectory termination, same rank as DedupKernel convergence)."""

_POOL_ATTEMPT_CAP = 512
"""Bound local candidate generation before uniform backfilling."""


def canonical_key(assignment: dict[str, Tier]) -> Key:
    """Canonical hashable form of one full-slot assignment."""
    return tuple(sorted(assignment.items()))


def eq1_iii_preference_order(
    records: list[tuple[Key, float | None, float]],
) -> list[Key]:
    """Sort historical samples by the paper's Eq. (1) precedence rule.

    `records` carries (key, raw score or None, mu) per sample. Order:
    feasible samples (mu <= 0) first — raw score DESC, ties broken by
    mu ASC (smaller violation = more headroom wins); then infeasible
    samples — mu ASC. Score-less feasible samples (defensive: the loop
    never produces them) sort after all scored feasible ones.
    Deterministic: equal (score, mu) pairs keep insertion order
    (Python sort stability).
    """
    def _order(rec: tuple[Key, float | None, float]) -> tuple[int, float, float]:
        _, score, mu = rec
        if mu > 0:
            return (1, 0.0, mu)
        return (0, -(score if score is not None else float("-inf")), mu)

    return [rec[0] for rec in sorted(records, key=_order)]


def preference_labels(ordered_keys: list[Key]) -> dict[Key, float]:
    """Normalized preference labels over the Eq. (1) order: r = 1 -
    (rank-1)/max(n-1, 1) in [0, 1]; best = 1, worst = 0."""
    n = len(ordered_keys)
    denom = max(n - 1, 1)
    return {key: 1.0 - i / denom for i, key in enumerate(ordered_keys)}


def encode_assignment(
    key: Key, tiers: dict[str, list[Tier]], slots: list[str]
) -> np.ndarray:
    """Ordinal feature encoding in [0, 1]^N (N = number of slots).

    Each slot's tier is mapped to its menu index scaled by
    1/(|menu|-1) — compact numeric features instead of one-hot
    (small-sample friendly, dimension stays N for heterogeneous menus).
    Single-tier menus encode as 0.0.
    """
    assignment = dict(key)
    features = np.empty(len(slots), dtype=np.float64)
    for j, slot in enumerate(slots):
        menu = tiers[slot]
        idx = menu.index(assignment[slot])
        features[j] = idx / (len(menu) - 1) if len(menu) > 1 else 0.0
    return features


def softmax_stable(scores: np.ndarray, tau: float = SOFTMAX_TAU) -> np.ndarray:
    """Numerically stable softmax: exp((f - max f)/tau), normalized.

    The max-subtraction keeps exp() in [exp(-range/tau), 1] so no
    overflow can occur at any predictor scale.
    """
    scaled = (np.asarray(scores, dtype=np.float64) - float(np.max(scores))) / tau
    weights = np.exp(scaled)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        # Degenerate pool (all -inf predictions): fall back to uniform.
        return np.full(len(weights), 1.0 / len(weights))
    return weights / total


class SurrogateBackend(Protocol):
    """Fit/predict contract shared by the rank_mlp / rank_xgb backends."""

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int) -> None: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class RankMLPBackend:
    """Tiny MLP regressor (borrowed PyTorch): Linear(N,24) -> ReLU ->
    Linear(24, 1), trained 80 full-batch AdamW steps (lr=1e-2,
    weight_decay=1e-2, MSE) from a FRESH deterministic init each round.

    Hermetic determinism: weights are drawn from the kernel's numpy RNG
    (no global torch seeding) and training runs single-threaded, so two
    kernels with the same seed produce bit-identical trajectories
    without touching any global RNG state.
    """

    HIDDEN = 24
    STEPS = 80
    LR = 1e-2
    WEIGHT_DECAY = 1e-2

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._model = None

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int) -> None:
        del seed  # init draws come from the kernel RNG; training is deterministic
        import torch

        n_in = x.shape[1]
        scale1 = 1.0 / np.sqrt(n_in)
        w1 = torch.from_numpy(
            (self._rng.standard_normal((n_in, self.HIDDEN)) * scale1).astype(
                np.float32
            )
        )
        b1 = torch.from_numpy(np.zeros(self.HIDDEN, dtype=np.float32))
        w2 = torch.from_numpy(
            (self._rng.standard_normal((self.HIDDEN, 1)) / np.sqrt(self.HIDDEN))
            .astype(np.float32)
        )
        b2 = torch.from_numpy(np.zeros(1, dtype=np.float32))

        model = torch.nn.Sequential(
            torch.nn.Linear(n_in, self.HIDDEN),
            torch.nn.ReLU(),
            torch.nn.Linear(self.HIDDEN, 1),
        )
        with torch.no_grad():
            model[0].weight.copy_(w1.T)
            model[0].bias.copy_(b1)
            model[2].weight.copy_(w2.T)
            model[2].bias.copy_(b2)

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.LR, weight_decay=self.WEIGHT_DECAY
            )
            loss_fn = torch.nn.MSELoss()
            x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
            model.train()
            for _ in range(self.STEPS):
                optimizer.zero_grad()
                loss = loss_fn(model(x_t).squeeze(-1), y_t)
                loss.backward()
                optimizer.step()
        finally:
            torch.set_num_threads(previous_threads)
        model.eval()
        self._model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        assert self._model is not None, "predict before fit"
        with torch.no_grad():
            x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            out = self._model(x_t).squeeze(-1).numpy().astype(np.float64)
        return out


_BACKENDS: dict[str, Callable[[np.random.Generator], SurrogateBackend]] = {
    "rank_mlp": lambda rng: RankMLPBackend(rng),
}


class RankSurrogateKernel:
    """Kernel protocol implementation: rank regression + softmax sampling.

    - Cold start: the first `N_STARTUP_TRIALS` suggestions are uniform
      random (deduplicated against evaluated + pending configs).
    - After warm-up: fit the backend on Eq. (1)-ranked preference
      labels, score a 64-candidate hybrid pool (50% 1-2-slot mutations
      of the Top-3 historical best, 50% uniform), and sample according
      to the tau-softmax over predicted preferences.
    - All randomness flows through one seeded numpy Generator consumed
      in a fixed order (checkpoint-replay safe, seed-reproducible).
    """

    def __init__(
        self,
        tiers: dict[str, list[Tier]],
        seed: int,
        constraint: ConstraintFn,
        *,
        backend: str = "rank_mlp",
    ) -> None:
        if not tiers or any(not menu for menu in tiers.values()):
            raise ValueError("kernel needs a non-empty tier menu per slot")
        if backend not in _BACKENDS:
            raise ValueError(f"unknown rank backend {backend!r}; choose from "
                             f"{sorted(_BACKENDS)}")
        self._tiers = {slot: list(tiers[slot]) for slot in sorted(tiers)}
        self._slots = sorted(tiers)
        self._rng = np.random.default_rng(seed)
        self._constraint = constraint
        self._backend: SurrogateBackend = _BACKENDS[backend](self._rng)
        # Insertion-ordered key -> (raw score or None, mu). Vetoed keys
        # support deduplication but never enter the design matrix.
        self._records: dict[Key, tuple[float | None, float]] = {}
        self._veto_keys: set[Key] = set()
        self._pending_keys: set[Key] = set()
        self._blocked_keys: set[Key] = set()
        self._scored_keys: list[Key] = []
        self._scored_count = 0
        self._pending = False
        self._fit_cache_n = -1

    # -- Kernel protocol ----------------------------------------------------

    def suggest(self, history: list[Trial]) -> dict[str, Tier]:
        """Propose one full-slot assignment (history unused: the kernel
        tracks its own keyed record, so duplicate re-tells stay
        idempotent)."""
        del history
        if self._pending:
            raise RuntimeError("sequential ask/tell: previous suggestion not told")
        exclude = self._blocked_keys
        if self._n_scored() < N_STARTUP_TRIALS:
            assignment = self._uniform_assignment(exclude)
        else:
            assignment = self._surrogate_assignment(exclude)
        key = canonical_key(assignment)
        self._pending = True
        self._pending_keys.add(key)
        self._blocked_keys.add(key)
        return assignment

    def tell(self, trial: Trial) -> None:
        """Record the outcome; the raw score is stored unmodified.

        Re-tells of an already-recorded key (DedupKernel duplicate
        closure) are idempotent no-ops.
        """
        if not self._pending:
            raise RuntimeError("tell without suggest")
        self._pending = False
        key = canonical_key(trial.assignment)
        self._pending_keys.discard(key)
        if key in self._records:
            return
        mu = float(self._constraint(dict(trial.assignment)))
        score = float(trial.score) if trial.score is not None else None
        self._records[key] = (score, mu)
        self._blocked_keys.add(key)
        if trial.status == "rejected":
            # Gate-rejected proposals are deduplicated but never ranked.
            self._veto_keys.add(key)
        else:
            self._scored_keys.append(key)
            self._scored_count += 1

    # -- internals -----------------------------------------------------------

    def _n_scored(self) -> int:
        """Scored (non-veto) record count — drives the warm-up phase."""
        return self._scored_count

    def _uniform_assignment(
        self, exclude: set[Key]
    ) -> dict[str, Tier]:
        """One uniform-random full-slot assignment outside `exclude`.

        Raises ProposalsExhausted when the remaining space is empty
        (normal termination — mirrors grid exhaustion).
        """
        for _ in range(_SAMPLE_CAP):
            assignment = {
                slot: menu[int(self._rng.integers(len(menu)))]
                for slot, menu in self._tiers.items()
            }
            key = canonical_key(assignment)
            if key not in exclude:
                return assignment
        raise ProposalsExhausted(
            "rank surrogate: uniform sampling found no unevaluated "
            f"assignment in {_SAMPLE_CAP} draws; space exhausted"
        )

    def _design_matrix(self) -> tuple[np.ndarray, np.ndarray, list[Key]]:
        keys = self._scored_keys
        records = [(key, *self._records[key]) for key in keys]
        order = eq1_iii_preference_order(records)
        labels = preference_labels(order)
        x = np.stack([encode_assignment(key, self._tiers, self._slots) for key in keys])
        y = np.array([labels[key] for key in keys], dtype=np.float64)
        return x, y, order

    def _fit_surrogate(self, x: np.ndarray, y: np.ndarray) -> None:
        if self._fit_cache_n == self._n_scored():
            return
        self._backend.fit(x, y, seed=0)  # backend RNGs are bound outside
        self._fit_cache_n = self._n_scored()

    def _candidate_pool(self, order: list[Key], exclude: set[Key]) -> list[Key]:
        """64 unevaluated candidates: 50% mutations of the Top-3 best,
        50% uniform. Deficit slots are back-filled with uniforms."""
        pool: dict[Key, None] = {}

        def _try_add(key: Key) -> bool:
            if key in exclude or key in pool:
                return False
            pool[key] = None
            return True

        top3 = order[:3]
        attempts = 0
        mutants = 0
        while mutants < MUTANT_COUNT and attempts < _POOL_ATTEMPT_CAP:
            attempts += 1
            base = dict(top3[int(self._rng.integers(len(top3)))])
            n_mut = int(self._rng.integers(1, 3))  # 1 or 2 positions
            mutable = [s for s in self._slots if len(self._tiers[s]) > 1]
            if not mutable:
                _try_add(canonical_key(base))
                mutants += 1
                continue
            for slot in self._rng.choice(mutable, size=min(n_mut, len(mutable)),
                                         replace=False):
                menu = self._tiers[str(slot)]
                current = menu.index(base[str(slot)])
                alternatives = [i for i in range(len(menu)) if i != current]
                base[str(slot)] = menu[alternatives[int(
                    self._rng.integers(len(alternatives))
                )]]
            if _try_add(canonical_key(base)):
                mutants += 1

        attempts = 0
        while len(pool) < N_CANDIDATES and attempts < _POOL_ATTEMPT_CAP:
            attempts += 1
            candidate = {
                slot: menu[int(self._rng.integers(len(menu)))]
                for slot, menu in self._tiers.items()
            }
            _try_add(canonical_key(candidate))

        if not pool:
            raise ProposalsExhausted(
                "rank surrogate: candidate pool empty; unevaluated space "
                "exhausted (normal termination)"
            )
        return list(pool)

    def _surrogate_assignment(self, exclude: set[Key]) -> dict[str, Tier]:
        x, y, order = self._design_matrix()
        self._fit_surrogate(x, y)
        pool = self._candidate_pool(order, exclude)
        pool_x = np.stack(
            [encode_assignment(key, self._tiers, self._slots) for key in pool]
        )
        scores = self._backend.predict(pool_x)
        probabilities = softmax_stable(scores, SOFTMAX_TAU)
        choice = int(self._rng.choice(len(pool), p=probabilities))
        return dict(pool[choice])
