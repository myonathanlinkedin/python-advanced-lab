from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Protocol, Tuple, Iterable, Any

class FitnessFunction(Protocol):
    def __call__(self, genotype: List[int]) -> float: ...

@dataclass(frozen=True)
class Individual:
    genotype: Tuple[int, ...]
    fitness: float = field(default=0.0)

@dataclass
class GAParameters:
    population_size: int
    chromosome_length: int
    crossover_rate: float
    mutation_rate: float
    generations: int
    selection_method: str = "tournament"  # or "roulette"
    tournament_size: int = 3
    random_seed: int | None = None
