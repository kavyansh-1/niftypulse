"""
validation.py
-------------
Purged walk-forward cross-validation splitter (timestamp-aware).

Design
------
Given a *panel* DataFrame (many symbols, same DatetimeIndex rows) the naive
row-index approach is wrong: embargo=6 rows covers only 6 pooled rows, which
may be only 6/50_symbols = 0.12 trading days of embargo per symbol.

This splitter operates on **unique sorted timestamps** in the DataFrame index.

For an expanding-window schedule:

  fold k:
    train  : unique_dates[0 : train_end_k]          (expanding)
    embargo: unique_dates[train_end_k : test_start_k]  (fixed embargo_bars dates)
    test   : unique_dates[test_start_k : test_end_k]   (fixed test_bars dates)

  fold 0: train = dates[0 : min_train_bars]
  fold k: train_end advances by step_bars dates per fold.

The returned indices are INTEGER POSITIONS into the DataFrame (compatible with
.iloc[]).

Follows Marcos Lopez de Prado "Advances in Financial Machine Learning"
Ch. 7, adapted to expanding window + date-based embargo.
"""

from __future__ import annotations

from typing import Generator, List, Tuple
import numpy as np
import pandas as pd


class WalkForwardSplitter:
    """
    Generates (train_indices, test_indices) pairs for a time-ordered panel.

    Parameters
    ----------
    min_train_bars : minimum number of unique dates in the first training window.
                     (Config key: min_train_bars; previously called train_bars.)
    test_bars      : number of unique dates in each test window.
    embargo_bars   : number of unique dates to skip between train end and test start.
    n_splits       : maximum number of folds to generate.
    step_bars      : how many dates to advance the train-end per fold
                     (defaults to test_bars → non-overlapping test windows).
    train_bars     : alias for min_train_bars (backwards compatibility).
    """

    def __init__(
        self,
        min_train_bars: int = 500,
        test_bars: int = 200,
        embargo_bars: int = 6,
        n_splits: int | None = 8,
        step_bars: int | None = None,
        train_bars: int | None = None,  # backwards-compat alias
    ):
        # Honour legacy train_bars kwarg
        if train_bars is not None and min_train_bars == 500:
            min_train_bars = train_bars
        self.min_train_bars = min_train_bars
        self.test_bars      = test_bars
        self.embargo_bars   = embargo_bars
        self.n_splits       = n_splits
        self.step_bars      = step_bars or test_bars

    # ------------------------------------------------------------------
    def _unique_dates(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return sorted unique dates from X's index (or row numbers if no DatetimeIndex)."""
        if isinstance(X, pd.DataFrame) and isinstance(X.index, pd.DatetimeIndex):
            return np.array(sorted(X.index.normalize().unique()))
        # Fallback: treat row positions as 'dates'
        return np.arange(len(X))

    def split(
        self,
        X: pd.DataFrame | np.ndarray,
        y=None,
        groups=None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yields (train_idx, test_idx) as integer-position arrays into X.

        The embargo and test windows are defined in unique-date space;
        the returned index arrays are row-level integer positions.
        """
        dates = self._unique_dates(X)
        n_dates = len(dates)

        # Map each date → list of row positions
        if isinstance(X, pd.DataFrame) and isinstance(X.index, pd.DatetimeIndex):
            date_to_rows: dict = {}
            norm = X.index.normalize()
            for pos, d in enumerate(norm):
                date_to_rows.setdefault(d, []).append(pos)
        else:
            date_to_rows = {i: [i] for i in range(n_dates)}

        splits_yielded = 0
        # Expanding window: train_end starts at min_train_bars and grows
        train_end_idx = self.min_train_bars   # exclusive index into dates[]

        while True:
            test_start_idx = train_end_idx + self.embargo_bars
            test_end_idx   = test_start_idx + self.test_bars

            if test_end_idx > n_dates:
                break

            train_dates = dates[:train_end_idx]
            test_dates  = dates[test_start_idx:test_end_idx]

            # Collect row positions for each date window
            train_rows: List[int] = []
            for d in train_dates:
                train_rows.extend(date_to_rows.get(d, []))
            test_rows: List[int] = []
            for d in test_dates:
                test_rows.extend(date_to_rows.get(d, []))

            if train_rows and test_rows:
                yield np.array(train_rows), np.array(test_rows)
                splits_yielded += 1

            if self.n_splits is not None and splits_yielded >= self.n_splits:
                break

            # Expand training window
            train_end_idx += self.step_bars

    def get_n_splits(self, X=None, **kwargs) -> int:
        """Return number of splits for the given dataset."""
        if X is None:
            return self.n_splits or -1
        return sum(1 for _ in self.split(X))
