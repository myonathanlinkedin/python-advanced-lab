from __future__ import annotations
import random
from custom_types import Individual, Population
from engine import run_ga, initialize_population, evaluate_population, tournament_selection, single_point_crossover, bit_flip_mutation

def binary_sum_fitness(individual: Individual) -> float:
    """Fitness function that counts the number of 1s in the gene sequence."""
    return sum(individual.genes)

def test_initialization():
    rng = random.Random(42)
    pop = initialize_population(5, 10, range(2), rng)
    assert len(pop) == 5
    for ind in pop:
        assert len(ind.genes) == 10
        assert all(g in (0, 1) for g in ind.genes)

def test_evaluation():
    rng = random.Random(42)
    pop = initialize_population(3, 5, range(2), rng)
    evaluate_population(pop, binary_sum_fitness)
    for ind in pop:
        assert 0 <= ind.fitness <= 5

def test_selection():
    rng = random.Random(42)
    pop = initialize_population(6, 4, range(2), rng)
    evaluate_population(pop, binary_sum_fitness)
    selected = tournament_selection(pop, 6, rng, tournament_size=2)
    assert len(selected) == 6
    # All selected individuals should have fitness >= 0
    assert all(ind.fitness >= 0 for ind in selected)

def test_crossover():
    rng = random.Random(42)
    parent1 = Individual([0, 0, 0, 0])
    parent2 = Individual([1, 1, 1, 1])
    child = single_point_crossover(parent1, parent2, rng)
    assert len(child.genes) == 4
    # Child should contain genes from both parents
    assert child.genes[:2] == parent1.genes[:2]
    assert child.genes[2:] == parent2.genes[2:]

def test_mutation():
    rng = random.Random(42)
    individual = Individual([0, 0, 0, 0])
    mutated = bit_flip_mutation(individual, 0.5, rng)
    # With seed 42, expect specific mutation outcome
    assert mutated.genes == [1, 0, 1, 0]

def test_zero_generations():
    rng = random.Random(42)
    final_pop = run_ga(
        pop_size=4,
        gene_length=6,
        gene_range=range(2),
        fitness_fn=binary_sum_fitness,
        generations=0,
        rng=rng,
        selection=tournament_selection,
        crossover=single_point_crossover,
        mutation=bit_flip_mutation,
        mutation_rate=0.1,
    )
    assert len(final_pop) == 4

def test_negative_generations():
    rng = random.Random(42)
    try:
        run_ga(
            pop_size=4,
            gene_length=6,
            gene_range=range(2),
            fitness_fn=binary_sum_fitness,
            generations=-1,
            rng=rng,
            selection=tournament_selection,
            crossover=single_point_crossover,
            mutation=bit_flip_mutation,
            mutation_rate=0.1,
        )
    except ValueError as e:
        assert str(e) == "Number of generations must be non-negative."
    else:
        assert False, "Expected ValueError for negative generations"

def test_fitness_improvement():
    rng = random.Random(42)
    final_pop = run_ga(
        pop_size=10,
        gene_length=8,
        gene_range=range(2),
        fitness_fn=binary_sum_fitness,
        generations=20,
        rng=rng,
        selection=tournament_selection,
        crossover=single_point_crossover,
        mutation=bit_flip_mutation,
        mutation_rate=0.05,
    )
    best_fitness = max(ind.fitness for ind in final_pop)
    assert best_fitness >= 6  # Expect at least 6 ones in best individual

def demo():
    rng = random.Random(123)
    final_pop = run_ga(
        pop_size=20,
        gene_length=12,
        gene_range=range(2),
        fitness_fn=binary_sum_fitness,
        generations=30,
        rng=rng,
        selection=tournament_selection,
        crossover=single_point_crossover,
        mutation=bit_flip_mutation,
        mutation_rate=0.02,
    )
    best = final_pop.best()
    print(f"Best individual: genes={best.genes}, fitness={best.fitness}")

if __name__ == "__main__":
    test_initialization()
    test_evaluation()
    test_selection()
    test_crossover()
    test_mutation()
    test_zero_generations()
    test_negative_generations()
    test_fitness_improvement()
    demo()
    print("All tests passed.")
