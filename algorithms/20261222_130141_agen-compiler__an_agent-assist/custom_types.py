from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Set, Protocol, runtime_checkable


@runtime_checkable
class OptimizationStrategy(Protocol):
    """Protocol for layer optimization strategies."""

    def apply(self, layers: List[Layer]) -> List[Layer]:
        """Return a new list of layers after applying the optimization."""
        pass
@dataclass(frozen=True, slots=True)
class Layer:
    """A high‑level neural‑network layer description."""
    name: str
    type: str  # e.g., "Conv", "Dense", "ReLU", "Pool", "Identity"
    params: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Model:
    """A sequence of layers forming a neural network."""
    layers: List[Layer] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Target:
    """Target accelerator description."""
    name: str
    supported_ops: Set[str]  # e.g., {"Conv", "ConvReLU", "Dense", "Pool"}
    instruction_cost: Dict[str, int]  # base cost per operation


@dataclass(frozen=True, slots=True)
class Instruction:
    """A low‑level instruction emitted for the target."""
    op_type: str
    params: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompilationResult:
    """Result of the compilation process."""
    instructions: List[Instruction]
    total_cost: int
