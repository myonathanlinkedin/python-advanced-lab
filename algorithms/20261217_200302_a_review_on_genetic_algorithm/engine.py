from __future__ import annotations
import random
from typing import List, Callable
from custom_types import Individual, Population, FitnessFunction, SelectionStrategy, CrossoverStrategy, MutationStrategy

def initialize_population(pop_size: int, gene_length: int, gene_range: range, rng: random.Random) -> Population:
    """Create an initial population with random genes."""
    population = Population()
    for _ in range(pop_size):
        genes = [rng.choice(gene_range) for _ in range(gene_length)]
        population.append(Individual(genes))
    return population

def evaluate_population(population: Population, fitness_fn: FitnessFunction) -> None:
    """Assign fitness values to all individuals in the population."""
    for individual in population:
        individual.fitness = fitness_fn(individual)

def tournament_selection(population: Population, num: int, rng: random.Random, tournament_size: int = 3) -> List[Individual]:
    """Select individuals using tournament selection."""
    selected = []
    for _ in range(num):
        competitors = rng.sample(population, tournament_size)
        winner = max(competitors, key=lambda ind: ind.fitness)
        selected.append(winner)
    return selected

def single_point_crossover(parent1: Individual, parent2: Individual, rng: random.Random) -> Individual:
    """Perform single-point crossover between two parents."""
    if len(parent1.genes) != len(parent2.genes):
        raise ValueError("Parents must have the same gene length.")
    point = rng.randint(1, len(parent1.genes) - 1)
    child_genes = parent1.genes[:point] + parent2.genes[point:]
    return Individual(child_genes)

def bit_flip_mutation(individual: Individual, mutation_rate: float, rng: random.Random) -> Individual:
    """Flip bits in the individual's genes with a given mutation rate."""
    new_genes = []
    for gene in individual.genes:
        if rng.random() < mutation_rate:
            new_genes.append(1 - gene)  # Assuming binary genes 0/1
        else:
            new_genes.append(gene)
    return Individual(new_genes)

def run_ga(
    pop_size: int,
    gene_length: int,
    gene_range: range,
    fitness_fn: FitnessFunction,
    generations: int,
    rng: random.Random,
    selection: SelectionStrategy,
    crossover: CrossoverStrategy,
    mutation: MutationStrategy,
    mutation_rate: float = 0.01,
) -> Population:
    """Execute the genetic algorithm and return the final population."""
    if generations < 0:
        raise ValueError("Number of generations must be non-negative.")
    population = initialize_population(pop_size, gene_length, gene_range, rng)
    evaluate_population(population, fitness_fn)

    for _ in range(generations):
        # Selection
        selected = selection(population, pop_size, rng)
        # Crossover
        offspring = Population()
        for i in range(0, pop_size, 2):
            parent1 = selected[i]
            parent2 = selected[(i + 1) % pop_size]
            child = crossover(parent1, parent2, rng)
            offspring.append(child)
        # Mutation
        mutated_offspring = Population()
        for child in offspring:
            mutated_child = mutation(child, rng)
            mutated_offspring.append(mutated_child)
        # Evaluate
        evaluate_population(mutated_offspring, fitness_fn)
        # Replacement
        population = mutated_offspring

    return population
