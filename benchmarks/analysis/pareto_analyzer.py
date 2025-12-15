"""
Pareto frontier analysis for kernel benchmarks.

Applies multi-objective optimization concepts (like SAE's L0-MSE Pareto frontier)
to analyze throughput-memory and latency-precision trade-offs.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class ParetoPoint:
    """A point in the Pareto frontier analysis."""

    implementation: str
    config_name: str
    objective1: float  # e.g., throughput
    objective2: float  # e.g., memory
    is_pareto_optimal: bool = False
    # Additional metadata
    metadata: Optional[dict] = None


def compute_pareto_frontier(
    points: List[Tuple[str, str, float, float]],
    maximize_obj1: bool = True,
    minimize_obj2: bool = True,
) -> List[ParetoPoint]:
    """
    Compute the Pareto frontier from a set of benchmark results.

    Inspired by SAE Pareto plots (L0 vs MSE): we find implementations
    that are not dominated by any other on the throughput-memory trade-off.

    Args:
        points: List of (implementation, config_name, objective1, objective2)
        maximize_obj1: If True, higher obj1 is better (e.g., throughput)
        minimize_obj2: If True, lower obj2 is better (e.g., memory)

    Returns:
        List of ParetoPoint with is_pareto_optimal marked
    """
    pareto_points = []

    for impl, config, obj1, obj2 in points:
        pareto_points.append(
            ParetoPoint(
                implementation=impl,
                config_name=config,
                objective1=obj1,
                objective2=obj2,
            )
        )

    # Check each point for Pareto optimality
    for i, point in enumerate(pareto_points):
        is_optimal = True

        for j, other in enumerate(pareto_points):
            if i == j:
                continue

            # Check if other dominates point
            # Domination: other is at least as good in all objectives
            # and strictly better in at least one

            if maximize_obj1:
                obj1_as_good = other.objective1 >= point.objective1
                obj1_better = other.objective1 > point.objective1
            else:
                obj1_as_good = other.objective1 <= point.objective1
                obj1_better = other.objective1 < point.objective1

            if minimize_obj2:
                obj2_as_good = other.objective2 <= point.objective2
                obj2_better = other.objective2 < point.objective2
            else:
                obj2_as_good = other.objective2 >= point.objective2
                obj2_better = other.objective2 > point.objective2

            # Other dominates point if as good in both and better in at least one
            if obj1_as_good and obj2_as_good and (obj1_better or obj2_better):
                is_optimal = False
                break

        point.is_pareto_optimal = is_optimal

    return pareto_points


def find_pareto_optimal(
    results: List[dict],
    obj1_key: str = "throughput_tflops",
    obj2_key: str = "memory_allocated_gb",
    maximize_obj1: bool = True,
    minimize_obj2: bool = True,
) -> List[dict]:
    """
    Find Pareto-optimal results from benchmark data.

    Args:
        results: List of benchmark result dictionaries
        obj1_key: Key for first objective (e.g., "throughput_tflops")
        obj2_key: Key for second objective (e.g., "memory_allocated_gb")
        maximize_obj1: Whether higher obj1 is better
        minimize_obj2: Whether lower obj2 is better

    Returns:
        List of Pareto-optimal result dictionaries with "pareto_optimal" flag
    """
    points = [
        (r["implementation"], r.get("config_name", ""), r[obj1_key], r[obj2_key])
        for r in results
    ]

    pareto_points = compute_pareto_frontier(
        points, maximize_obj1=maximize_obj1, minimize_obj2=minimize_obj2
    )

    # Add pareto_optimal flag to results
    for i, r in enumerate(results):
        r["pareto_optimal"] = pareto_points[i].is_pareto_optimal

    return results


def compute_pareto_distance(
    results: List[dict],
    obj1_key: str = "throughput_tflops",
    obj2_key: str = "memory_allocated_gb",
    maximize_obj1: bool = True,
    minimize_obj2: bool = True,
) -> List[dict]:
    """
    Compute distance of each point to the Pareto frontier.

    Points on the frontier have distance 0. Points further from
    the frontier are worse trade-offs.

    Args:
        results: List of benchmark result dictionaries
        obj1_key: Key for first objective
        obj2_key: Key for second objective
        maximize_obj1: Whether higher obj1 is better
        minimize_obj2: Whether lower obj2 is better

    Returns:
        Results with added "pareto_distance" field
    """
    # First find Pareto frontier
    results = find_pareto_optimal(
        results, obj1_key, obj2_key, maximize_obj1, minimize_obj2
    )

    # Get frontier points
    frontier = [r for r in results if r.get("pareto_optimal", False)]

    if not frontier:
        for r in results:
            r["pareto_distance"] = 0.0
        return results

    # Normalize objectives for distance computation
    all_obj1 = [r[obj1_key] for r in results]
    all_obj2 = [r[obj2_key] for r in results]

    obj1_range = max(all_obj1) - min(all_obj1) + 1e-10
    obj2_range = max(all_obj2) - min(all_obj2) + 1e-10

    def normalize(val, vals, val_range):
        return (val - min(vals)) / val_range

    # Compute distance to nearest frontier point
    for r in results:
        if r.get("pareto_optimal", False):
            r["pareto_distance"] = 0.0
            continue

        r_obj1_norm = normalize(r[obj1_key], all_obj1, obj1_range)
        r_obj2_norm = normalize(r[obj2_key], all_obj2, obj2_range)

        min_dist = float("inf")
        for f in frontier:
            f_obj1_norm = normalize(f[obj1_key], all_obj1, obj1_range)
            f_obj2_norm = normalize(f[obj2_key], all_obj2, obj2_range)

            # Euclidean distance in normalized space
            dist = (
                (r_obj1_norm - f_obj1_norm) ** 2 + (r_obj2_norm - f_obj2_norm) ** 2
            ) ** 0.5
            min_dist = min(min_dist, dist)

        r["pareto_distance"] = min_dist

    return results


def compute_hypervolume(
    results: List[dict],
    obj1_key: str = "throughput_tflops",
    obj2_key: str = "memory_allocated_gb",
    reference_point: Optional[Tuple[float, float]] = None,
    maximize_obj1: bool = True,
    minimize_obj2: bool = True,
) -> float:
    """
    Compute the hypervolume indicator for a Pareto frontier.

    Hypervolume is a quality metric for Pareto frontiers -
    larger hypervolume indicates a better frontier.

    Args:
        results: List of benchmark result dictionaries
        obj1_key: Key for first objective
        obj2_key: Key for second objective
        reference_point: Reference point for hypervolume (worst case point)
        maximize_obj1: Whether higher obj1 is better
        minimize_obj2: Whether lower obj2 is better

    Returns:
        Hypervolume value
    """
    # Get Pareto-optimal points
    results = find_pareto_optimal(
        results, obj1_key, obj2_key, maximize_obj1, minimize_obj2
    )

    frontier = [
        (r[obj1_key], r[obj2_key]) for r in results if r.get("pareto_optimal", False)
    ]

    if not frontier:
        return 0.0

    # Default reference point
    if reference_point is None:
        if maximize_obj1:
            ref_obj1 = 0.0
        else:
            ref_obj1 = max(p[0] for p in frontier) * 1.1

        if minimize_obj2:
            ref_obj2 = max(p[1] for p in frontier) * 1.1
        else:
            ref_obj2 = 0.0

        reference_point = (ref_obj1, ref_obj2)

    # Transform to maximization problem for hypervolume calculation
    def transform(points, ref):
        transformed = []
        for obj1, obj2 in points:
            t_obj1 = obj1 if maximize_obj1 else -obj1
            t_obj2 = -obj2 if minimize_obj2 else obj2
            transformed.append((t_obj1, t_obj2))
        t_ref = (
            reference_point[0] if maximize_obj1 else -reference_point[0],
            -reference_point[1] if minimize_obj2 else reference_point[1],
        )
        return transformed, t_ref

    t_frontier, t_ref = transform(frontier, reference_point)

    # Sort by first objective (descending after transformation)
    t_frontier.sort(key=lambda x: x[0], reverse=True)

    # Calculate 2D hypervolume
    hypervolume = 0.0
    prev_obj2 = t_ref[1]

    for obj1, obj2 in t_frontier:
        if obj2 > prev_obj2:  # Point contributes to hypervolume
            width = obj1 - t_ref[0]
            height = obj2 - prev_obj2
            hypervolume += width * height
            prev_obj2 = obj2

    return hypervolume
