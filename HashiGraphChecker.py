from puzzle import HashiGrid
from memetic import solve_memetic


grid = HashiGrid(
    rows=5,
    cols=5,
    islands_input=[
        (0, 0, 2),
        (0, 2, 3),
        (0, 4, 1),
        (2, 0, 2),
        (2, 2, 4),
        (2, 4, 2),
        (4, 2, 2),
    ],
)

result = solve_memetic(
    grid=grid,
    population_size=60,
    generations=500,
    mutation_rate=0.05,
    elite_count=2,
    tournament_size=3,
    local_search_steps=30,
    seed=42,
)

print("Solved:", result.solved)
print("Fitness:", result.fitness)
print("Cost:", result.cost)
print("Generations:", result.generations)

print("\nBridges:")
for bridge in result.bridges:
    print(bridge)

valid, errors = grid.validate_bridges(result.bridges, require_exact=True)
print("\nValid:", valid, "Errors:", errors)
print("\nPuzzle:")
print(grid.render(result.bridges))
