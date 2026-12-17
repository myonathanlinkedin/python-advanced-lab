from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Protocol, Callable, Iterable, Any

@dataclass
class Individual:
    """Represents a candidate solution in the genetic algorithm."""
    genes: List[int]
    fitness: float = field(default=0.0, compare=False)

class Population(List[Individual]):
    """A list of Individuals with convenience methods."""
    def __init__(self, individuals: Iterable[Individual] | None = None):
        super().__init__(individuals or [])

    def best(self) -> Individual:
        """Return the individual with the highest fitness."""
        return max(self, key=lambda ind: ind.fitness)

class FitnessFunction(Protocol):
    """Protocol for a fitness evaluation function."""
    def __call__(self, individual: Individual) -> float: ...

class SelectionStrategy(Protocol):
    """Protocol for a selection strategy."""
    def __call__(self, population: Population, num: int, rng: random.Random) -> List[Individual]: ...

class CrossoverStrategy(Protocol):
    """Protocol for a crossover strategy."""
    def __call__(self, parent1: Individual, parent2: Individual, rng: random.Random) -> Individual: ...

class MutationStrategy(Protocol):
    """Protocol for a mutation strategy."""
    def __call__(self, individual: Individual, rng: random.Random) -> Individual: ...
