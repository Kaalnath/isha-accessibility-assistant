"""Split a frame sequence into short temporal windows."""
from __future__ import annotations


def make_windows(n_items: int, size: int = 1, stride: int | None = None) -> list[tuple[int, int]]:
    """Return ``(start, end)`` index ranges (end exclusive) covering ``n_items``.

    ``size`` frames per window, advancing by ``stride`` (defaults to ``size``,
    i.e. non-overlapping). A sequence shorter than ``size`` yields one window.
    """
    if size < 1:
        raise ValueError("size must be >= 1")
    stride = size if stride is None else stride
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if n_items <= 0:
        return []
    if n_items <= size:
        return [(0, n_items)]
    windows = []
    start = 0
    while start < n_items:
        end = min(start + size, n_items)
        windows.append((start, end))
        if end == n_items:
            break
        start += stride
    return windows
