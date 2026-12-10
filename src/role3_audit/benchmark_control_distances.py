"""Synthetic spatial-distance benchmark; timings are not Bucharest findings."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from shapely import STRtree
from shapely.geometry import box
from shapely.ops import unary_union


def benchmark(sizes=(100, 1000, 5000)) -> list[dict]:
    """Compare exact union distance with indexed nearest distance, including setup."""
    results = []
    for size in sizes:
        rng = np.random.default_rng(314159)
        vegetation = [box(x, y, x + 6, y + 8) for x, y in rng.uniform(0, 2000, (size, 2))]
        built = [box(x, y, x + 10, y + 12) for x, y in rng.uniform(0, 2000, (size, 2))]
        times = {"union": [], "index": []}
        for _ in range(3):
            start = perf_counter(); union = unary_union(vegetation)
            baseline = np.array([g.distance(union) for g in built])
            times["union"].append(perf_counter() - start)
            start = perf_counter(); tree = STRtree(vegetation)
            indexed = np.array([g.distance(vegetation[tree.nearest(g)]) for g in built])
            times["index"].append(perf_counter() - start)
            np.testing.assert_allclose(baseline, indexed, rtol=0, atol=1e-9)
            assert np.array_equal(baseline > 15, indexed > 15)
        results.append({"features_each": size, "union_seconds_median": float(np.median(times["union"])),
                        "index_seconds_median": float(np.median(times["index"])),
                        "max_distance_difference_m": float(np.max(np.abs(baseline - indexed))),
                        "classifications_equal": True})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps({"category": "synthetic performance benchmark",
        "method": "seed 314159; uniform 2 km square; 6x8 m vegetation and 10x12 m built polygons; three repeats; setup included",
        "results": benchmark()}, indent=2))
