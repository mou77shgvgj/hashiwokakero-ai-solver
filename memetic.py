from dataclasses import dataclass
import random
from typing import Any

from genetic_algorithm import (
    calculate_cost,
    convert_to_bridges,
    create_population,
    crossover,
    is_solution,
    mutate,
    select_parent,
)
from puzzle import Bridge, HashiGrid


@dataclass
class MemeticResult:
    bridge_counts: list[int]
    bridges: list[Bridge]
    fitness: float
    cost: float
    generations: int
    solved: bool
    history: list[dict[str, Any]]


def improve_by_local_search(
    chromosome: list[int],
    grid: HashiGrid,
    candidates: list[tuple[int, int, str]],
    local_search_steps: int,
    rng: random.Random,
) -> list[int]:
    current = chromosome[:]
    current_cost = calculate_cost(current, grid, candidates)
    n = len(current)
    if n == 0 or local_search_steps <= 0 or current_cost == 0:
        return current

    for _ in range(local_search_steps):
        if current_cost == 0:
            break
        improved = False
        indices = list(range(n))
        rng.shuffle(indices)

        for i in indices:
            old_val = current[i]
            alt_vals = [v for v in (0, 1, 2) if v != old_val]
            rng.shuffle(alt_vals)

            best_val, best_c = old_val, current_cost
            for val in alt_vals:
                current[i] = val
                c = calculate_cost(current, grid, candidates)
                if c < best_c:
                    best_c, best_val = c, val

            if best_c < current_cost:
                current[i] = best_val
                current_cost = best_c
                improved = True
                break
            current[i] = old_val

        if not improved:
            break

    return current


def solve_memetic(
    grid: HashiGrid,
    population_size: int = 60,
    generations: int = 500,
    mutation_rate: float = 0.05,
    elite_count: int = 2,
    tournament_size: int = 3,
    local_search_steps: int = 30,
    seed: int | None = None,
) -> MemeticResult:
    if population_size < 2 or generations < 0 or not (0 <= mutation_rate <= 1):
        raise ValueError("Invalid population_size, generations, or mutation_rate.")
    if not (0 <= elite_count < population_size) or tournament_size < 1 or local_search_steps < 0:
        raise ValueError("Invalid elite_count, tournament_size, or local_search_steps.")
    if not grid.islands:
        raise ValueError("The puzzle must contain at least one island.")

    candidates = grid.possible_bridges()
    if not candidates:
        raise ValueError("The puzzle has no possible bridges.")

    rng = random.Random(seed)
    population = [
        improve_by_local_search(ind, grid, candidates, local_search_steps, rng)
        for ind in create_population(population_size, len(candidates), rng)
    ]

    best_overall: list[int] | None = None
    best_cost = float("inf")
    history: list[dict[str, Any]] = []
    completed_gen = 0

    for gen in range(generations + 1):
        costs = [calculate_cost(ind, grid, candidates) for ind in population]
        best_idx = min(range(len(population)), key=costs.__getitem__)

        if costs[best_idx] < best_cost:
            best_overall = population[best_idx][:]
            best_cost = costs[best_idx]

        history.append({
            "generation": gen,
            "best_cost": best_cost,
            "best_fitness": -best_cost,
            "average_cost": sum(costs) / len(costs),
        })
        completed_gen = gen

        if best_cost == 0 or gen == generations:
            break

        ranked = sorted(range(len(population)), key=costs.__getitem__)
        next_pop = [population[i][:] for i in ranked[:elite_count]]

        while len(next_pop) < population_size:
            p1 = select_parent(population, costs, tournament_size, rng)
            p2 = select_parent(population, costs, tournament_size, rng)
            c1, c2 = crossover(p1, p2, rng)

            c1 = improve_by_local_search(
                mutate(c1, mutation_rate, rng), grid, candidates, local_search_steps, rng
            )
            next_pop.append(c1)

            if len(next_pop) < population_size:
                c2 = improve_by_local_search(
                    mutate(c2, mutation_rate, rng), grid, candidates, local_search_steps, rng
                )
                next_pop.append(c2)

        population = next_pop

    assert best_overall is not None
    return MemeticResult(
        bridge_counts=best_overall,
        bridges=convert_to_bridges(best_overall, candidates),
        fitness=-best_cost,
        cost=best_cost,
        generations=completed_gen,
        solved=is_solution(best_overall, grid, candidates),
        history=history,
    )
