import random

# Gene Expression Algorithm: create a timetable assigning subjects to time slots.
subjects = ["Math", "Physics", "Chemistry", "CS", "English"]
slots = ["9 AM", "10 AM", "11 AM", "12 PM", "1 PM"]

POPULATION_SIZE = 10
GENERATIONS = 50
MUTATION_RATE = 0.1
random.seed(42)

# Lower preference cost is better. Edit these values to reflect timetable rules.
# Rows are subjects; columns correspond to slots in the 'slots' list.
preference_cost = {
    "Math":      [0, 1, 2, 3, 4],
    "Physics":   [0, 1, 2, 3, 4],
    "Chemistry": [0, 1, 2, 3, 4],
    "CS":        [0, 1, 2, 3, 4],
    "English":   [0, 1, 2, 3, 4],
}

def generate_chromosome():
    """A chromosome is a permutation: each subject gets one unique slot."""
    return random.sample(range(len(slots)), len(subjects))

def gene_expression(chromosome):
    """Decode numeric genes into a readable subject-to-time timetable."""
    return {subjects[i]: slots[chromosome[i]] for i in range(len(subjects))}

def fitness(chromosome):
    """Maximize reciprocal of total preference cost plus any slot conflicts."""
    assigned_slots = chromosome
    conflicts = len(assigned_slots) - len(set(assigned_slots))
    preference_penalty = sum(
        preference_cost[subjects[i]][chromosome[i]]
        for i in range(len(subjects))
    )
    return 1 / (1 + conflicts * 100 + preference_penalty)

def selection(population):
    candidates = random.sample(population, min(3, len(population)))
    return max(candidates, key=fitness)

def crossover(parent1, parent2):
    """Order-preserving repair keeps every slot exactly once."""
    point = random.randint(1, len(parent1) - 1)
    child = parent1[:point] + parent2[point:]
    used = set()
    missing = [x for x in range(len(slots)) if x not in child]
    for i in range(len(child)):
        if child[i] in used:
            child[i] = missing.pop(0)
        used.add(child[i])
    return child

def mutation(chromosome):
    child = chromosome.copy()
    if random.random() < MUTATION_RATE:
        i, j = random.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]
    return child

def gene_expression_algorithm():
    population = [generate_chromosome() for _ in range(POPULATION_SIZE)]
    best = max(population, key=fitness).copy()

    for _ in range(GENERATIONS):
        new_population = [best.copy()]  # Preserve best chromosome.
        while len(new_population) < POPULATION_SIZE:
            parent1 = selection(population)
            parent2 = selection(population)
            child = mutation(crossover(parent1, parent2))
            new_population.append(child)
        population = new_population
        generation_best = max(population, key=fitness)
        if fitness(generation_best) > fitness(best):
            best = generation_best.copy()

    return best

if __name__ == "__main__":
    best_chromosome = gene_expression_algorithm()
    print("BEST TIMETABLE")
    for subject, time in gene_expression(best_chromosome).items():
        print(f"{subject}: {time}")
    print("Fitness:", round(fitness(best_chromosome), 4))
