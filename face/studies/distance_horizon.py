"""Check for a turnover beyond 16 steps using the frozen score grid."""

from functools import partial

from .distance_mechanism import extended_scores
from .distance_study import main

if __name__ == "__main__":
    main(
        partial(extended_scores, late=True),
        name="horizon",
        pools=("covered", "half", "opposite", "external"),
    )
