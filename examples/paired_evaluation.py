"""Compare two systems on the same illustrative retrieval questions."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import mean


@dataclass(frozen=True)
class Outcome:
    source: str
    baseline_ok: bool
    candidate_ok: bool

    @property
    def difference(self) -> int:
        return int(self.candidate_ok) - int(self.baseline_ok)


def clustered_bootstrap(
    outcomes: list[Outcome], samples: int = 5000, seed: int = 42
) -> tuple[float, float]:
    """Return illustrative percentile bounds by resampling whole source groups."""
    groups = defaultdict(list)
    for row in outcomes:
        groups[row.source].append(row.difference)
    buckets = list(groups.values())
    rng = Random(seed)
    estimates = sorted(
        mean(value for group in rng.choices(buckets, k=len(buckets)) for value in group)
        for _ in range(samples)
    )
    return estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]


def main() -> None:
    # Fictional paired outcomes. Questions from one source can share failure causes.
    outcomes = [
        Outcome("returns", True, True),
        Outcome("returns", False, True),
        Outcome("shipping", False, True),
        Outcome("shipping", False, False),
        Outcome("invoices", True, False),
        Outcome("invoices", True, True),
        Outcome("delivery", True, True),
        Outcome("delivery", False, True),
    ]
    baseline = mean(row.baseline_ok for row in outcomes)
    candidate = mean(row.candidate_ok for row in outcomes)
    gain = mean(row.difference for row in outcomes)
    bounds = clustered_bootstrap(outcomes)

    assert baseline == 0.5 and candidate == 0.75 and gain == 0.25
    assert clustered_bootstrap([Outcome("same", True, True)]) == (0, 0)
    print(f"Baseline: {baseline:.1%} | Candidate: {candidate:.1%}")
    print(f"Paired gain: {gain * 100:+.1f} percentage points")
    print(f"Illustrative interval: [{bounds[0] * 100:+.1f}, {bounds[1] * 100:+.1f}] points")


if __name__ == "__main__":
    main()
