from dataclasses import dataclass
from typing import List, Callable, Any

@dataclass
class Individual:
    chromosome: List[int]
    fitness: float = 0.0

@dataclass
class GAParameters:
    population_size: int
    chromosome_length: int
    crossover_rate: float
    mutation_rate: float
    generations: int
    selection_method: str  # 'tournament' or 'roulette'
    tournament_size: int = 3

FitnessFunction = Callable[[Individual], float]
