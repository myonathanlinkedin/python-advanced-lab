import random
from custom_types import GAParameters, Individual
from engine import GeneticAlgorithm

def fitness_function(individual: Individual) -> float:
    return float(sum(individual.chromosome))

def run_demo() -> None:
    params = GAParameters(
        population_size=20,
        chromosome_length=10,
        crossover_rate=0.7,
        mutation_rate=0.01,
        generations=50,
        selection_method='tournament',
        tournament_size=3
    )
    rng = random.Random(42)
    ga = GeneticAlgorithm(fitness_function, params, rng)
    best = ga.run()
    print(f"Best chromosome: {best.chromosome}")
    print(f"Best fitness: {best.fitness}")

def run_tests() -> None:
    rng = random.Random(12345)
    params = GAParameters(
        population_size=5,
        chromosome_length=8,
        crossover_rate=0.8,
        mutation_rate=0.2,
        generations=10,
        selection_method='tournament',
        tournament_size=2
    )
    ga = GeneticAlgorithm(fitness_function, params, rng)

    # Test initialization
    ga.initialize_population()
    assert len(ga.population) == params.population_size
    for ind in ga.population:
        assert len(ind.chromosome) == params.chromosome_length
        assert all(bit in (0, 1) for bit in ind.chromosome)

    # Test evaluation
    ga.evaluate_population()
    for ind in ga.population:
        assert ind.fitness == float(sum(ind.chromosome))

    # Test selection
    parent1, parent2 = ga.select_parents()
    assert parent1 in ga.population
    assert parent2 in ga.population

    # Test crossover
    child1, child2 = ga.crossover(parent1, parent2)
    assert len(child1.chromosome) == params.chromosome_length
    assert len(child2.chromosome) == params.chromosome_length
    # Ensure children are not identical to parents unless crossover not applied
    if ga.rng.random() > params.crossover_rate:
        assert child1.chromosome == parent1.chromosome
        assert child2.chromosome == parent2.chromosome

    # Test mutation
    original_chrom = child1.chromosome[:]
    ga.mutate(child1)
    # Mutation may or may not change bits; ensure bits remain 0 or 1
    assert all(bit in (0, 1) for bit in child1.chromosome)
    # If mutation rate is 0, no change
    ga_zero_mut = GeneticAlgorithm(fitness_function, GAParameters(
        population_size=5,
        chromosome_length=8,
        crossover_rate=0.8,
        mutation_rate=0.0,
        generations=10,
        selection_method='tournament',
        tournament_size=2
    ), rng)
    ga_zero_mut.initialize_population()
    ind = ga_zero_mut.population[0]
    chrom_before = ind.chromosome[:]
    ga_zero_mut.mutate(ind)
    assert ind.chromosome == chrom_before

    # Test run determinism
    ga1 = GeneticAlgorithm(fitness_function, params, random.Random(999))
    best1 = ga1.run()
    ga2 = GeneticAlgorithm(fitness_function, params, random.Random(999))
    best2 = ga2.run()
    assert best1.chromosome == best2.chromosome
    assert best1.fitness == best2.fitness

    # Edge case: zero population size
    try:
        GeneticAlgorithm(fitness_function, GAParameters(
            population_size=0,
            chromosome_length=8,
            crossover_rate=0.8,
            mutation_rate=0.2,
            generations=10,
            selection_method='tournament',
            tournament_size=2
        ), rng)
        assert False, "Expected ValueError for zero population size"
    except ValueError:
        pass

    # Edge case: zero chromosome length
    try:
        GeneticAlgorithm(fitness_function, GAParameters(
            population_size=5,
            chromosome_length=0,
            crossover_rate=0.8,
            mutation_rate=0.2,
            generations=10,
            selection_method='tournament',
            tournament_size=2
        ), rng)
        assert False, "Expected ValueError for zero chromosome length"
    except ValueError:
        pass

    print("All tests passed.")

if __name__ == '__main__':
    run_tests()
    run_demo()
