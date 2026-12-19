"""Generate paired starts and goals in the stock TB3 sandbox."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import dist
from pathlib import Path
from random import Random

_POSTS = tuple((x, y, 0.15) for x in (-1.1, 0.0, 1.1) for y in (-1.1, 0.0, 1.1))


@dataclass(frozen=True)
class Scenario:
    """World-frame metres for one paired trial with fixed sandbox posts."""

    id: int
    spawn: tuple[float, float]
    goal: tuple[float, float]
    obstacles: list[tuple[float, float, float]]


def make_scenarios(n: int = 30, seed: int = 2026) -> list[Scenario]:
    """Sample within the map's interior, separated from the walls and posts."""
    if type(n) is not int or n < 0:
        raise ValueError("scenario count must be a nonnegative integer")
    rng = Random(seed)

    def point() -> tuple[float, float]:
        # Interior rectangle of nav2_bringup/maps/tb3_sandbox.yaml and its PGM.
        while True:
            xy = (round(rng.uniform(-1.7, 1.7), 4), round(rng.uniform(-1.3, 1.3), 4))
            if all(dist(xy, (x, y)) - r >= 0.5 for x, y, r in _POSTS):
                return xy

    scenarios: list[Scenario] = []
    pairs = set()
    while len(scenarios) < n:
        spawn, goal = point(), point()
        if dist(spawn, goal) >= 2.0 and (spawn, goal) not in pairs:
            pairs.add((spawn, goal))
            scenarios.append(Scenario(len(scenarios), spawn, goal, list(_POSTS)))
    return scenarios


def main() -> None:
    """Write the predeclared scenario set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps([asdict(s) for s in make_scenarios()]) + "\n")


if __name__ == "__main__":
    main()
