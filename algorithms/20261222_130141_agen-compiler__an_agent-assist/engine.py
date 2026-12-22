from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Set

from custom_types import (
    Layer,
    Model,
    Target,
    Instruction,
    CompilationResult,
    OptimizationStrategy,
)


@dataclass(slots=True)
class FuseConvReLU:
    """Fuse a Conv layer immediately followed by a ReLU into a ConvReLU op."""

    def apply(self, layers: List[Layer]) -> List[Layer]:
        fused: List[Layer] = []
        i = 0
        while i < len(layers):
            cur = layers[i]
            nxt = layers[i + 1] if i + 1 < len(layers) else None
            if (
                cur.type == "Conv"
                and nxt is not None
                and nxt.type == "ReLU"
            ):
                # Create a fused layer
                fused_params = {**cur.params, **nxt.params}
                fused.append(
                    Layer(
                        name=f"{cur.name}_fused_{nxt.name}",
                        type="ConvReLU",
                        params=fused_params,
                    )
                )
                i += 2  # skip the next layer (ReLU)
            else:
                fused.append(cur)
                i += 1
        return fused


@dataclass(slots=True)
class RemoveRedundantIdentity:
    """Remove layers that are pure identity (no effect)."""

    def apply(self, layers: List[Layer]) -> List[Layer]:
        return [layer for layer in layers if layer.type != "Identity"]


class Agent:
    """Selects applicable optimization strategies for a given target."""

    def __init__(self, target: Target):
        self.target = target
        self.strategies: List[OptimizationStrategy] = self._select_strategies()

    def _select_strategies(self) -> List[OptimizationStrategy]:
        strategies: List[OptimizationStrategy] = []
        # FuseConvReLU is only useful if the target supports the fused op.
        if "ConvReLU" in self.target.supported_ops:
            strategies.append(FuseConvReLU())
        # Identity removal is universally safe.
        strategies.append(RemoveRedundantIdentity())
        return strategies

    def optimize(self, model: Model) -> Model:
        layers = model.layers
        for strat in self.strategies:
            layers = strat.apply(layers)
        return Model(layers=layers)


def _layer_to_instruction(layer: Layer, target: Target) -> Instruction:
    """Translate a single layer into a target instruction."""
    if layer.type not in target.supported_ops:
        raise ValueError(
            f"Target '{target.name}' does not support operation '{layer.type}'."
        )
    return Instruction(op_type=layer.type, params=layer.params)


def compile_model(model: Model, target: Target) -> CompilationResult:
    """
    Compile a high‑level Model into a list of Instructions for the given Target.
    The process consists of:
      1. Agent‑assisted optimization.
      2. Translation of each optimized layer into an Instruction.
      3. Accumulation of the total cost using target.instruction_cost.
    """
    agent = Agent(target)
    optimized_model = agent.optimize(model)

    instructions: List[Instruction] = []
    total_cost = 0

    for layer in optimized_model.layers:
        instr = _layer_to_instruction(layer, target)
        instructions.append(instr)
        # Cost lookup is guaranteed by the earlier support check.
        total_cost += target.instruction_cost[instr.op_type]

    return CompilationResult(instructions=instructions, total_cost=total_cost)
