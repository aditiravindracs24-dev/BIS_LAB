import math
import random
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Cuckoo Search: tune Random Forest hyperparameters on the Iris dataset.
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Each candidate: [n_estimators, max_depth, min_samples_split,
#                  min_samples_leaf, max_features]
BOUNDS = [(10, 200), (2, 20), (2, 10), (1, 5), (1, 4)]
N_NESTS, ITERATIONS, PA = 6, 8, 0.25
random.seed(42)
np.random.seed(42)

def decode(candidate):
    values = [int(np.clip(round(candidate[i]), *BOUNDS[i]))
              for i in range(len(BOUNDS))]
    return {
        "n_estimators": values[0],
        "max_depth": values[1],
        "min_samples_split": values[2],
        "min_samples_leaf": values[3],
        "max_features": values[4]
    }

def fitness(candidate):
    params = decode(candidate)
    model = RandomForestClassifier(**params, random_state=42, n_jobs=1)
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring="accuracy")
    return 1 - scores.mean()  # Lower is better.

def generate_nest():
    return np.array([np.random.uniform(low, high) for low, high in BOUNDS])

def levy_flight():
    beta = 1.5
    numerator = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    denominator = (math.gamma((1 + beta) / 2) * beta *
                   (2 ** ((beta - 1) / 2)))
    sigma = (numerator / denominator) ** (1 / beta)
    u = np.random.normal(0, sigma, len(BOUNDS))
    v = np.random.normal(0, 1, len(BOUNDS))
    return 0.01 * u / (np.abs(v) ** (1 / beta) + 1e-12)

nests = [generate_nest() for _ in range(N_NESTS)]
fitness_values = [fitness(nest) for nest in nests]
best_index = int(np.argmin(fitness_values))
best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]

for iteration in range(ITERATIONS):
    for i in range(N_NESTS):
        new_nest = nests[i] + levy_flight()
        for j, (low, high) in enumerate(BOUNDS):
            new_nest[j] = np.clip(new_nest[j], low, high)
        new_fitness = fitness(new_nest)

        j = random.randrange(N_NESTS)
        if new_fitness < fitness_values[j]:
            nests[j] = new_nest.copy()
            fitness_values[j] = new_fitness

    # Abandon the worst nests and replace them with fresh random nests.
    n_abandon = max(1, int(PA * N_NESTS))
    worst_indices = np.argsort(fitness_values)[-n_abandon:]
    for index in worst_indices:
        nests[index] = generate_nest()
        fitness_values[index] = fitness(nests[index])

    current_best = int(np.argmin(fitness_values))
    if fitness_values[current_best] < best_fitness:
        best_nest = nests[current_best].copy()
        best_fitness = fitness_values[current_best]
    print(f"Iteration {iteration + 1}: Best Fitness = {best_fitness:.4f}")

best_params = decode(best_nest)
print("\\nBEST RANDOM FOREST PARAMETERS")
print(best_params)
model = RandomForestClassifier(**best_params, random_state=42, n_jobs=1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\\nTEST ACCURACY:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("\\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))
