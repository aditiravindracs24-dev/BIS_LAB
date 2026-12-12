import numpy as np

# Grey Wolf Optimization: distribute 100 working hours among 4 employees.
N_WOLVES = 10
ITERATIONS = 100
DIMENSIONS = 4
LOWER_BOUND, UPPER_BOUND = 0, 100
TOTAL_HOURS = 100
rng = np.random.default_rng(42)

def fitness(position):
    """Minimize squared deviation from an equal 25-hour allocation."""
    target = TOTAL_HOURS / DIMENSIONS
    return np.sum((position - target) ** 2)

wolves = rng.uniform(
    LOWER_BOUND, UPPER_BOUND, size=(N_WOLVES, DIMENSIONS)
)

for iteration in range(ITERATIONS):
    scores = np.array([fitness(wolf) for wolf in wolves])
    sorted_indices = np.argsort(scores)
    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    a = 2 - 2 * iteration / ITERATIONS  # Decreases exploration over time.

    for i in range(N_WOLVES):
        current = wolves[i].copy()
        r1, r2 = rng.random(DIMENSIONS), rng.random(DIMENSIONS)
        A1, C1 = 2 * a * r1 - a, 2 * r2
        D_alpha = np.abs(C1 * alpha - current)
        X1 = alpha - A1 * D_alpha

        r1, r2 = rng.random(DIMENSIONS), rng.random(DIMENSIONS)
        A2, C2 = 2 * a * r1 - a, 2 * r2
        D_beta = np.abs(C2 * beta - current)
        X2 = beta - A2 * D_beta

        r1, r2 = rng.random(DIMENSIONS), rng.random(DIMENSIONS)
        A3, C3 = 2 * a * r1 - a, 2 * r2
        D_delta = np.abs(C3 * delta - current)
        X3 = delta - A3 * D_delta

        wolves[i] = np.clip((X1 + X2 + X3) / 3, LOWER_BOUND, UPPER_BOUND)

scores = np.array([fitness(wolf) for wolf in wolves])
best_solution = wolves[int(np.argmin(scores))]
print("BEST WORKLOAD DISTRIBUTION")
for i, hours in enumerate(best_solution, start=1):
    print(f"Employee {i}: {hours:.2f} hours")
print("Total Hours:", round(float(np.sum(best_solution)), 2))
print("Fitness:", round(float(fitness(best_solution)), 4))
