import random
from typing import List, Tuple
from custom_types import Individual, GAParameters, FitnessFunction

class GeneticAlgorithm:
    def __init__(self, fitness_func: FitnessFunction, params: GAParameters, rng: random.Random = None):
        if params.population_size <= 0:
            raise ValueError("population_size must be positive")
        if params.chromosome_length <= 0:
            raise ValueError("chromosome_length must be positive")
        if not (0.0 <= params.crossover_rate <= 1.0):
            raise ValueError("crossover_rate must be in [0,1]")
        if not (0.0 <= params.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0,1]")
        if params.selection_method not in ('tournament', 'roulette'):
            raise ValueError("selection_method must be 'tournament' or 'roulette'")
        self.fitness_func = fitness_func
        self.params = params
        self.rng = rng or random.Random()
        self.population: List[Individual] = []

    def initialize_population(self) -> None:
        self.population = []
        for _ in range(self.params.population_size):
            chromosome = [self.rng.randint(0, 1) for _ in range(self.params.chromosome_length)]
            self.population.append(Individual(chromosome=chromosome))

    def evaluate_population(self) -> None:
        for individual in self.population:
            individual.fitness = self.fitness_func(individual)

    def select_parents(self) -> Tuple[Individual, Individual]:
        if self.params.selection_method == 'tournament':
            return self._tournament_selection(), self._tournament_selection()
        else:
            return self._roulette_selection(), self._roulette_selection()

    def _tournament_selection(self) -> Individual:
        participants = self.rng.sample(self.population, self.params.tournament_size)
        best = max(participants, key=lambda ind: ind.fitness)
        return best

    def _roulette_selection(self) -> Individual:
        total_fitness = sum(ind.fitness for ind in self.population)
        if total_fitness == 0:
            return self.rng.choice(self.population)
        pick = self.rng.uniform(0, total_fitness)
        current = 0.0
        for ind in self.population:
            current += ind.fitness
            if current >= pick:
                return ind
        return self.population[-1]

    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        if self.rng.random() > self.params.crossover_rate:
            return Individual(chromosome=parent1.chromosome[:]), Individual(chromosome=parent2.chromosome[:])
        point = self.rng.randint(1, self.params.chromosome_length - 1)
        child1_chrom = parent1.chromosome[:point] + parent2.chromosome[point:]
        child2_chrom = parent2.chromosome[:point] + parent1.chromosome[point:]
        return Individual(chromosome=child1_chrom), Individual(chromosome=child2_chrom)

    def mutate(self, individual: Individual) -> None:
        for i in range(self.params.chromosome_length):
            if self.rng.random() < self.params.mutation_rate:
                individual.chromosome[i] ^= 1  # flip bit

    def run(self) -> Individual:
        self.initialize_population()
        self.evaluate_population()
        best = max(self.population, key=lambda ind: ind.fitness)
        for _ in range(self.params.generations):
            new_population: List[Individual] = []
            while len(new_population) < self.params.population_size:
                parent1, parent2 = self.select_parents()
                child1, child2 = self.crossover(parent1, parent2)
                self.mutate(child1)
                self.mutate(child2)
                new_population.extend([child1, child2])
            self.population = new_population[:self.params.population_size]
            self.evaluate_population()
            current_best = max(self.population, key=lambda ind: ind.fitness)
            if current_best.fitness > best.fitness:
                best = current_best
        return best
