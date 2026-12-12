import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Parallel Cellular Algorithm: smooth a small grayscale image using neighbours.
# The input is a sample 3x3 grayscale image; replace it with your own pixel matrix.
SIZE = 3
ITERATIONS = 20
TARGET = 50
rng = np.random.default_rng(42)
grid = rng.integers(10, 100, size=(SIZE, SIZE))

def fitness(value):
    """Lower fitness means the pixel is closer to the target intensity."""
    return (int(value) - TARGET) ** 2

def get_neighbours(i, j, current_grid):
    neighbours = []
    for x in range(max(0, i - 1), min(SIZE, i + 2)):
        for y in range(max(0, j - 1), min(SIZE, j + 2)):
            if (x, y) != (i, j):
                neighbours.append(current_grid[x, y])
    return neighbours

def update_cell(task):
    i, j, current_grid = task
    current = current_grid[i, j]
    neighbours = get_neighbours(i, j, current_grid)
    best_neighbour = min(neighbours, key=fitness)
    return best_neighbour if fitness(best_neighbour) < fitness(current) else current

with ThreadPoolExecutor() as executor:
    for iteration in range(ITERATIONS):
        # Every cell reads the same previous grid, so updates are simultaneous.
        tasks = [(i, j, grid.copy()) for i in range(SIZE) for j in range(SIZE)]
        results = list(executor.map(update_cell, tasks))
        grid = np.array(results).reshape(SIZE, SIZE)
        print(f"\\nIteration {iteration + 1}")
        print(grid)

print("\\nFINAL ENHANCED IMAGE / GRID")
print(grid)
total_fitness = sum(fitness(value) for value in grid.flatten())
print("Total Fitness:", total_fitness)
print("Target Intensity:", TARGET)
