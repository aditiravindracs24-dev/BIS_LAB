import random

# Genetic Algorithm: assign 6 doctors to 3 shifts.
doctors = ["D1", "D2", "D3", "D4", "D5", "D6"]
shifts = ["M", "E", "N"]

POPULATION_SIZE = 10
GENERATIONS = 100
MUTATION_RATE = 0.1
random.seed(42)

def generate_population():
    """Create random rosters; one gene represents one doctor's shift."""
    return [[random.choice(shifts) for _ in doctors]
            for _ in range(POPULATION_SIZE)]

def calculate_fitness(chromosome):
    """Fitness is 1 when exactly 2 doctors are assigned to each shift."""
    morning = chromosome.count("M")
    evening = chromosome.count("E")
    night = chromosome.count("N")
    penalty = abs(morning - 2) + abs(evening - 2) + abs(night - 2)
    return 1 / (1 + penalty)

def selection(population):
    """Tournament selection: return the fittest of 3 random candidates."""
    candidates = random.sample(population, 3)
    return max(candidates, key=calculate_fitness)

def crossover(parent1, parent2):
    """Single-point crossover."""
    point = random.randint(1, len(doctors) - 1)
    return parent1[:point] + parent2[point:]

def mutation(chromosome):
    """Randomly change one doctor's shift with the mutation probability."""
    child = chromosome.copy()
    if random.random() < MUTATION_RATE:
        index = random.randrange(len(doctors))
        child[index] = random.choice(shifts)
    return child

def genetic_algorithm():
    population = generate_population()
    best = max(population, key=calculate_fitness)

    for _ in range(GENERATIONS):
        new_population = [best.copy()]  # Elitism: preserve the best roster.
        while len(new_population) < POPULATION_SIZE:
            p1 = selection(population)
            p2 = selection(population)
            child = mutation(crossover(p1, p2))
            new_population.append(child)

        population = new_population
        generation_best = max(population, key=calculate_fitness)
        if calculate_fitness(generation_best) > calculate_fitness(best):
            best = generation_best.copy()
        if calculate_fitness(best) == 1.0:
            break
    return best

if __name__ == "__main__":
    best_roster = genetic_algorithm()
    print("BEST DUTY DOCTOR SCHEDULE")
    for doctor, shift in zip(doctors, best_roster):
        shift_name = {"M": "Morning", "E": "Evening", "N": "Night"}[shift]
        print(f"{doctor} -> {shift_name}")
    print("Morning =", best_roster.count("M"))
    print("Evening =", best_roster.count("E"))
    print("Night =", best_roster.count("N"))
    print("Conflicts =", sum(abs(best_roster.count(s) - 2) for s in shifts))
    print("Fitness =", round(calculate_fitness(best_roster), 3))
