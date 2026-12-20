"""Helpers shared by the research scripts.

Imports only numpy, because some scripts that use it also run steps in
other environments that do not have this package installed.
"""

from __future__ import annotations

import numpy as np


def paired(y, a, b, rng, n=2000, digits=5):
    """Mean Brier(a) - Brier(b) and its bootstrap 95% interval.

    ``rng`` is the calling script's own generator: each script draws its
    resamples from it in call order. ``digits=None`` leaves the values
    unrounded.
    """
    d = (a - y) ** 2 - (b - y) ** 2
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    if digits is None:
        return [float(d.mean()), *np.percentile(boots, [2.5, 97.5]).tolist()]
    return [
        round(float(d.mean()), digits),
        *np.round(np.percentile(boots, [2.5, 97.5]), digits).tolist(),
    ]


def injury_reports(store):
    """data/injury_reports, the official reports as scripts/injury_archive.py
    builds them. Nothing else writes that table, so stop with that hint when
    it is empty."""
    reports = store.load("injury_reports")
    if reports.empty:
        raise SystemExit(
            "data/injury_reports is missing: run scripts/injury_archive.py first"
        )
    return reports
