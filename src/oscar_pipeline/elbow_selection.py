"""Post-hoc elbow/knee-point checkpoint selection (spec section 6.B).

This is deliberately **not** used to stop training early — it only picks a
checkpoint after the fact, from an already-recorded ``validation/mNoCoAP``
curve. Two methods are attempted, in order:

1. Kneedle (``kneed`` package, concave/increasing curve) if installed.
2. A dependency-free max-distance-from-chord fallback (the same geometric
   idea Kneedle is built on: normalize the curve to a unit square, connect
   the first and last point with a straight line, and pick the point with
   the largest perpendicular distance from that line).

Both operate on a smoothed copy of the curve (simple moving average) because
small/noisy validation curves make raw second-derivative detection
unreliable — see the README caveat this module's callers should surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class ElbowResult:
    elbow_epoch: int | None
    method: str
    smoothed_values: list[float]
    rationale: str


def _moving_average(values: Sequence[float], window: int = 3) -> list[float]:
    if window <= 1 or len(values) < window:
        return list(values)
    smoothed = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        window_slice = values[lo:hi]
        smoothed.append(sum(window_slice) / len(window_slice))
    return smoothed


def _max_distance_from_chord(
    epochs: Sequence[int], values: Sequence[float]
) -> int | None:
    n = len(values)
    if n < 3:
        return None
    x_min, x_max = min(epochs), max(epochs)
    y_min, y_max = min(values), max(values)
    x_range = (x_max - x_min) or 1.0
    y_range = (y_max - y_min) or 1.0
    norm_x = [(e - x_min) / x_range for e in epochs]
    norm_y = [(v - y_min) / y_range for v in values]

    x1, y1 = norm_x[0], norm_y[0]
    x2, y2 = norm_x[-1], norm_y[-1]
    line_dx, line_dy = x2 - x1, y2 - y1
    line_len = (line_dx**2 + line_dy**2) ** 0.5
    if line_len == 0:
        return None

    best_index = None
    best_distance = -1.0
    for i in range(n):
        px, py = norm_x[i] - x1, norm_y[i] - y1
        # perpendicular distance from point to the chord line
        distance = abs(px * line_dy - py * line_dx) / line_len
        if distance > best_distance:
            best_distance = distance
            best_index = i
    return epochs[best_index] if best_index is not None else None


def find_elbow_epoch(
    epochs: Sequence[int],
    values: Sequence[float],
    smoothing_window: int = 3,
    min_points: int = 4,
) -> ElbowResult:
    if len(values) < min_points or len(epochs) != len(values):
        return ElbowResult(
            elbow_epoch=None,
            method="insufficient_data",
            smoothed_values=list(values),
            rationale=(
                f"Need at least {min_points} (epoch, metric) points to run "
                f"elbow detection; got {len(values)}."
            ),
        )

    smoothed = _moving_average(list(values), window=smoothing_window)

    try:
        from kneed import KneeLocator  # type: ignore

        locator = KneeLocator(
            list(epochs),
            smoothed,
            curve="concave",
            direction="increasing",
        )
        if locator.knee is not None:
            return ElbowResult(
                elbow_epoch=int(locator.knee),
                method="kneedle",
                smoothed_values=smoothed,
                rationale=(
                    "Kneedle algorithm (concave/increasing) on the "
                    f"moving-average-smoothed (window={smoothing_window}) "
                    "validation/mNoCoAP curve."
                ),
            )
    except ImportError:
        pass
    except Exception:  # pragma: no cover - kneed can be finicky on odd curves
        pass

    elbow = _max_distance_from_chord(list(epochs), smoothed)
    return ElbowResult(
        elbow_epoch=elbow,
        method="max_distance_from_chord",
        smoothed_values=smoothed,
        rationale=(
            "Kneedle unavailable or inconclusive; fell back to the point of "
            "maximum perpendicular distance from the chord connecting the "
            f"first and last (smoothed, window={smoothing_window}) points."
        ),
    )
