from __future__ import annotations
import random
from typing import List, Tuple, Callable
from custom_types import Individual, GAParameters, FitnessFunction

def _initialize_population(params: GAParameters, rng: random.Random) -> List[Individual]:
    population: List[Individual] = []
    for _ in range(params.population_size):
        genotype = tuple(rng.randint(0, 1) for _ in range(params.chromosome_length))
        population.append(Individual(genotype=genotype))
    return population

def _evaluate_population(population: List[Individual], fitness_fn: FitnessFunction) -> List[Individual]:
    return [Individual(ind.genotype, fitness_fn(list(ind.genotype))) for ind in population]

def _tournament_selection(population: List[Individual], rng: random.Random, k: int) -> Individual:
    competitors = rng.sample(population, k)
    return max(competitors, key=lambda ind: ind.fitness)

def _roulette_selection(population: List[Individual], rng: random.Random) -> Individual:
    total_fitness = sum(ind.fitness for ind in population)
    if total_fitness == 0:
        return rng.choice(population)
    pick = rng.uniform(0, total_fitness)
    current = 0.0
    for ind in population:
        current += ind.fitness
        if current >= pick:
            return ind
    return population[-1]

def _select_parents(population: List[Individual], rng: random.Random, params: GAParameters) -> Tuple[Individual, Individual]:
    if params.selection_method == "tournament":
        parent1 = _tournament_selection(population, rng, params.tournament_size)
        parent2 = _tournament_selection(population, rng, params.tournament_size)
    else:
        parent1 = _roulette_selection(population, rng)
        parent2 = _roulette_selection(population, rng)
    return parent1, parent2

def _crossover(parent1: Individual, parent2: Individual, rng: random.Random, crossover_rate: float) -> Tuple[Individual, Individual]:
    if rng.random() > crossover_rate:
        return parent1, parent2
    point = rng.randint(1, len(parent1.genotype) - 1)
    child1_genotype = parent1.genotype[:point] + parent2.genotype[point:]
    child2_genotype = parent2.genotype[:point] + parent1.genotype[point:]
    return Individual(child1_genotype), Individual(child2_genotype)

def _mutate(individual: Individual, rng: random.Random, mutation_rate: float) -> Individual:
    genotype = list(individual.genotype)
    for i in range(len(genotype)):
        if rng.random() < mutation_rate:
            genotype[i] ^= 1
    return Individual(tuple(genotype))

def run_ga(fitness_fn: FitnessFunction, params: GAParameters) -> Individual:
    rng = random.Random(params.random_seed)
    population = _initialize_population(params, rng)
    population = _evaluate_population(population, fitness_fn)

    best_individual = max(population, key=lambda ind: ind.fitness)

    for _ in range(params.generations):
        new_population: List[Individual] = []
        while len(new_population) < params.population_size:
            parent1, parent2 = _select_parents(population, rng, params)
            child1, child2 = _crossover(parent1, parent2, rng, params.crossover_rate)
            child1 = _mutate(child1, rng, params.mutation_rate)
            child2 = _mutate(child2, rng, params.mutation_rate)
            new_population.extend([child1, child2])
        population = _evaluate_population(new_population[:params.population_size], fitness_fn)
        current_best = max(population, key=lambda ind: ind.fitness)
        if current_best.fitness > best_individual.fitness:
            best_individual = current_best
    return best_individual
