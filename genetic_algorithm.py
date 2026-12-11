from dataclasses import dataclass
import random
from typing import Any

from puzzle import HashiGrid, Bridge


@dataclass
class GeneticResult:
    bridge_counts: list[int]
    bridges: list[Bridge]
    fitness: float
    cost: float
    generations: int
    solved: bool
    history: list[dict[str, Any]]


def validate_chromosome(chromosome: list[int], bridge_total: int) -> None:
    if len(chromosome) != bridge_total:
        raise ValueError(f"Expected {bridge_total} genes, got {len(chromosome)}.")
    if any(gene not in (0, 1, 2) for gene in chromosome):
        raise ValueError("Each gene must be 0, 1, or 2.")


def convert_to_bridges(
    chromosome: list[int],
    candidates: list[tuple[int, int, str]],
) -> list[Bridge]:
    validate_chromosome(chromosome, len(candidates))
    return [
        Bridge(u, v, count)
        for (u, v, _), count in zip(candidates, chromosome)
        if count > 0
    ]


def count_crossings(grid: HashiGrid, bridges: list[Bridge]) -> int:
    segments = [grid._segment(bridge) for bridge in bridges]
    return sum(
        1
        for i in range(len(segments))
        for j in range(i + 1, len(segments))
        if grid._crosses(segments[i], segments[j])
    )


def count_components(grid: HashiGrid, bridges: list[Bridge]) -> int:
    parent = {island_id: island_id for island_id in grid.islands}

    def find(island_id: int) -> int:
        while parent[island_id] != island_id:
            parent[island_id] = parent[parent[island_id]]
            island_id = parent[island_id]
        return island_id

    for bridge in bridges:
        root_u = find(bridge.u)
        root_v = find(bridge.v)
        if root_u != root_v:
            parent[root_v] = root_u

    return len({find(island_id) for island_id in grid.islands})


def calculate_cost(
    chromosome: list[int],
    grid: HashiGrid,
    candidates: list[tuple[int, int, str]],
) -> float:
    bridges = convert_to_bridges(chromosome, candidates)
    degrees = grid.current_degrees(bridges)

    degree_error = 0
    capacity_error = 0

    for island_id, island in grid.islands.items():
        actual = degrees[island_id]
        required = island.required
        degree_error += abs(required - actual)
        capacity_error += max(0, actual - required)

    crossings = count_crossings(grid, bridges)
    disconnected = max(0, count_components(grid, bridges) - 1)

    return (
        degree_error * 10
        + capacity_error * 50
        + crossings * 25
        + disconnected * 40
    )


def calculate_fitness(
    chromosome: list[int],
    grid: HashiGrid,
    candidates: list[tuple[int, int, str]],
) -> float:
    return -calculate_cost(chromosome, grid, candidates)


def create_individual(bridge_total: int, rng: random.Random) -> list[int]:
    return [rng.randint(0, 2) for _ in range(bridge_total)]


def create_population(
    population_size: int,
    bridge_total: int,
    rng: random.Random,
) -> list[list[int]]:
    return [create_individual(bridge_total, rng) for _ in range(population_size)]


def select_parent(
    population: list[list[int]],
    costs: list[float],
    tournament_size: int,
    rng: random.Random,
) -> list[int]:
    selected = rng.sample(range(len(population)), min(tournament_size, len(population)))
    winner = min(selected, key=lambda index: costs[index])
    return population[winner][:]


def crossover(
    parent1: list[int],
    parent2: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    if len(parent1) != len(parent2):
        raise ValueError("Parent chromosomes must have equal lengths.")
    child1, child2 = [], []
    for gene1, gene2 in zip(parent1, parent2):
        if rng.random() < 0.5:
            child1.append(gene1)
            child2.append(gene2)
        else:
            child1.append(gene2)
            child2.append(gene1)
    return child1, child2


def mutate(
    chromosome: list[int],
    mutation_rate: float,
    rng: random.Random,
) -> list[int]:
    result = chromosome[:]
    for index in range(len(result)):
        if rng.random() < mutation_rate:
            result[index] = rng.choice([v for v in (0, 1, 2) if v != result[index]])
    return result


def is_solution(
    chromosome: list[int],
    grid: HashiGrid,
    candidates: list[tuple[int, int, str]],
) -> bool:
    bridges = convert_to_bridges(chromosome, candidates)
    valid, _ = grid.validate_bridges(bridges, require_exact=True)
    return valid


def solve_genetic(
    grid: HashiGrid,
    population_size: int = 60,
    generations: int = 500,
    mutation_rate: float = 0.05,
    elite_count: int = 2,
    tournament_size: int = 3,
    seed: int | None = None,
) -> GeneticResult:
    if population_size < 2 or generations < 0 or not (0 <= mutation_rate <= 1):
        raise ValueError("Invalid GA parameters.")
    if not (0 <= elite_count < population_size) or tournament_size < 1:
        raise ValueError("Invalid elite_count or tournament_size.")
    if not grid.islands:
        raise ValueError("The puzzle must contain at least one island.")

    candidates = grid.possible_bridges()
    if not candidates:
        raise ValueError("The puzzle has no possible bridges.")

    rng = random.Random(seed)
    population = create_population(population_size, len(candidates), rng)

    best_chromosome = None
    best_cost = float("inf")
    history = []
    completed_generations = 0

    for generation in range(generations + 1):
        costs = [calculate_cost(ind, grid, candidates) for ind in population]
        best_index = min(range(len(population)), key=costs.__getitem__)

        if costs[best_index] < best_cost:
            best_chromosome = population[best_index][:]
            best_cost = costs[best_index]

        history.append({
            "generation": generation,
            "best_cost": best_cost,
            "best_fitness": -best_cost,
            "average_cost": sum(costs) / len(costs),
        })
        completed_generations = generation

        if best_cost == 0 or generation == generations:
            break

        ranked = sorted(range(len(population)), key=costs.__getitem__)
        next_population = [population[index][:] for index in ranked[:elite_count]]

        while len(next_population) < population_size:
            parent1 = select_parent(population, costs, tournament_size, rng)
            parent2 = select_parent(population, costs, tournament_size, rng)
            child1, child2 = crossover(parent1, parent2, rng)
            next_population.append(mutate(child1, mutation_rate, rng))
            if len(next_population) < population_size:
                next_population.append(mutate(child2, mutation_rate, rng))

        population = next_population

    assert best_chromosome is not None
    return GeneticResult(
        bridge_counts=best_chromosome,
        bridges=convert_to_bridges(best_chromosome, candidates),
        fitness=-best_cost,
        cost=best_cost,
        generations=completed_generations,
        solved=is_solution(best_chromosome, grid, candidates),
        history=history,
    )
