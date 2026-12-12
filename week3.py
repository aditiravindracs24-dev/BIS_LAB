import random
import numpy as np
import matplotlib.pyplot as plt

# Ant Colony Optimization: find a short round trip through all cities.
distances = np.array([
    [0, 2, 9, 10, 7],
    [2, 0, 6, 4, 3],
    [9, 6, 0, 8, 5],
    [10, 4, 8, 0, 6],
    [7, 3, 5, 6, 0]
], dtype=float)

cities = ["A", "B", "C", "D", "E"]
N = len(cities)
N_ANTS = 5
ITERATIONS = 100
ALPHA, BETA = 1.0, 2.0
RHO, Q = 0.5, 100.0
random.seed(42)
np.random.seed(42)

pheromone = np.ones((N, N))
heuristic = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if i != j:
            heuristic[i, j] = 1 / distances[i, j]

def select_next_city(current, unvisited):
    weights = [
        (pheromone[current, city] ** ALPHA) *
        (heuristic[current, city] ** BETA)
        for city in unvisited
    ]
    total = sum(weights)
    probabilities = [w / total for w in weights]
    return random.choices(unvisited, weights=probabilities, k=1)[0]

def calculate_distance(tour):
    total = sum(distances[tour[i], tour[i + 1]] for i in range(len(tour) - 1))
    return total + distances[tour[-1], tour[0]]  # Return to starting city.

best_tour = None
best_distance = float("inf")
convergence = []

for _ in range(ITERATIONS):
    all_tours = []
    for _ant in range(N_ANTS):
        start = random.randrange(N)
        tour = [start]
        unvisited = [city for city in range(N) if city != start]

        while unvisited:
            next_city = select_next_city(tour[-1], unvisited)
            tour.append(next_city)
            unvisited.remove(next_city)

        distance = calculate_distance(tour)
        all_tours.append((tour, distance))
        if distance < best_distance:
            best_distance = distance
            best_tour = tour.copy()

    pheromone *= (1 - RHO)  # Evaporation.
    for tour, distance in all_tours:
        deposit = Q / distance
        for i in range(N):
            a, b = tour[i], tour[(i + 1) % N]
            pheromone[a, b] += deposit
            pheromone[b, a] += deposit
    convergence.append(best_distance)

route = [cities[i] for i in best_tour]
route.append(route[0])
print("BEST ROUTE FOUND:", " -> ".join(route))
print("Total Distance:", best_distance)

plt.plot(convergence)
plt.xlabel("Iteration")
plt.ylabel("Best Distance")
plt.title("ACO Convergence Graph")
plt.grid(True)
plt.tight_layout()
plt.show()
