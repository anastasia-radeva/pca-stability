"""Print removal fractions for a geometric (log-spaced) grid of remaining population sizes.

Example: python src/size_grid.py --start 1000 --stop 10 --points 15
"""

from __future__ import annotations

import argparse


def removal_fractions(start: int, stop: int, points: int) -> list[str]:
    """Return removal fractions (as strings) for sizes from `start` down to `stop`, excluding `start`."""

    ratio = (stop / start) ** (1 / (points - 1))
    sizes = sorted({round(start * ratio**i) for i in range(points)}, reverse=True)
    return [f"{1 - size / start:.4f}".rstrip("0").rstrip(".") for size in sizes if size < start]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True, help="Population size before perturbation")
    parser.add_argument("--stop", type=int, required=True, help="Smallest remaining population size")
    parser.add_argument("--points", type=int, default=15, help="Grid points including the start size")
    args = parser.parse_args()
    print(" ".join(removal_fractions(args.start, args.stop, args.points)))


if __name__ == "__main__":
    main()
