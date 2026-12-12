import numpy as np
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Binary PSO: choose a useful subset of Iris dataset features.
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
n_features = X.shape[1]

N_PARTICLES = 10
ITERATIONS = 30
W, C1, C2 = 0.7, 1.5, 1.5
rng = np.random.default_rng(42)

def fitness(position):
    """Minimize classification error plus a small feature-count penalty."""
    selected = np.where(position == 1)[0]
    if len(selected) == 0:
        return 1.0
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    accuracy = cross_val_score(model, X[:, selected], y, cv=5).mean()
    feature_penalty = len(selected) / n_features
    return 0.95 * (1 - accuracy) + 0.05 * feature_penalty

def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, - sigmoid_limit, sigmoid_limit)))

sigmoid_limit = 60
positions = rng.integers(0, 2, size=(N_PARTICLES, n_features))
velocities = rng.uniform(-1, 1, size=(N_PARTICLES, n_features))
pbest = positions.copy()
pbest_fitness = np.array([fitness(p) for p in positions])
best_index = np.argmin(pbest_fitness)
gbest = pbest[best_index].copy()
gbest_fitness = pbest_fitness[best_index]

for _ in range(ITERATIONS):
    for i in range(N_PARTICLES):
        r1 = rng.random(n_features)
        r2 = rng.random(n_features)
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (pbest[i] - positions[i])
            + C2 * r2 * (gbest - positions[i])
        )
        probabilities = sigmoid(velocities[i])
        positions[i] = (rng.random(n_features) < probabilities).astype(int)

        current_fitness = fitness(positions[i])
        if current_fitness < pbest_fitness[i]:
            pbest[i] = positions[i].copy()
            pbest_fitness[i] = current_fitness

    best_index = np.argmin(pbest_fitness)
    if pbest_fitness[best_index] < gbest_fitness:
        gbest = pbest[best_index].copy()
        gbest_fitness = pbest_fitness[best_index]

selected_features = np.where(gbest == 1)[0]
print("BEST FEATURE SUBSET")
if len(selected_features):
    for index in selected_features:
        print("-", feature_names[index])
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    accuracy = cross_val_score(model, X[:, selected_features], y, cv=5).mean()
    print("Selected Features:", len(selected_features))
    print("Cross-validation Accuracy:", round(accuracy * 100, 2), "%")
    print("Fitness:", round(gbest_fitness, 4))
else:
    print("No features selected.")
