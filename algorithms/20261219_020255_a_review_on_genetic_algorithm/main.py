from __future__ import annotations
import unittest
from custom_types import GAParameters
from engine import run_ga

def bit_sum_fitness(genotype):
    return sum(genotype)

class TestGeneticAlgorithm(unittest.TestCase):
    def test_initialization_size(self):
        params = GAParameters(
            population_size=10,
            chromosome_length=5,
            crossover_rate=0.7,
            mutation_rate=0.1,
            generations=0,
            random_seed=42
        )
        best = run_ga(bit_sum_fitness, params)
        self.assertEqual(len(best.genotype), 5)

    def test_mutation_rate_zero(self):
        params = GAParameters(
            population_size=4,
            chromosome_length=4,
            crossover_rate=0.7,
            mutation_rate=0.0,
            generations=1,
            random_seed=1
        )
        best = run_ga(bit_sum_fitness, params)
        # With zero mutation, genotype should be unchanged after crossover
        # Since crossover may change, but mutation won't
        self.assertTrue(all(bit in (0,1) for bit in best.genotype))

    def test_crossover_rate_zero(self):
        params = GAParameters(
            population_size=4,
            chromosome_length=4,
            crossover_rate=0.0,
            mutation_rate=0.1,
            generations=1,
            random_seed=2
        )
        best = run_ga(bit_sum_fitness, params)
        self.assertTrue(all(bit in (0,1) for bit in best.genotype))

    def test_population_size_one(self):
        params = GAParameters(
            population_size=1,
            chromosome_length=6,
            crossover_rate=0.7,
            mutation_rate=0.1,
            generations=5,
            random_seed=3
        )
        best = run_ga(bit_sum_fitness, params)
        self.assertEqual(len(best.genotype), 6)

    def test_generations_zero(self):
        params = GAParameters(
            population_size=5,
            chromosome_length=5,
            crossover_rate=0.7,
            mutation_rate=0.1,
            generations=0,
            random_seed=4
        )
        best = run_ga(bit_sum_fitness, params)
        self.assertTrue(best.fitness >= 0)

    def test_reproducibility(self):
        params1 = GAParameters(
            population_size=10,
            chromosome_length=8,
            crossover_rate=0.6,
            mutation_rate=0.05,
            generations=10,
            random_seed=99
        )
        params2 = GAParameters(
            population_size=10,
            chromosome_length=8,
            crossover_rate=0.6,
            mutation_rate=0.05,
            generations=10,
            random_seed=99
        )
        best1 = run_ga(bit_sum_fitness, params1)
        best2 = run_ga(bit_sum_fitness, params2)
        self.assertEqual(best1.genotype, best2.genotype)
        self.assertEqual(best1.fitness, best2.fitness)

    def test_negative_fitness(self):
        def neg_fitness(genotype):
            return -sum(genotype)
        params = GAParameters(
            population_size=6,
            chromosome_length=4,
            crossover_rate=0.7,
            mutation_rate=0.1,
            generations=3,
            random_seed=5
        )
        best = run_ga(neg_fitness, params)
        self.assertTrue(best.fitness <= 0)

if __name__ == "__main__":
    unittest.main()
    # Demo: maximize number of 1s in a 20-bit chromosome
    demo_params = GAParameters(
        population_size=50,
        chromosome_length=20,
        crossover_rate=0.8,
        mutation_rate=0.02,
        generations=30,
        random_seed=123
    )
    best_individual = run_ga(bit_sum_fitness, demo_params)
    print(f"Best genotype: {best_individual.genotype}")
    print(f"Best fitness: {best_individual.fitness}")
