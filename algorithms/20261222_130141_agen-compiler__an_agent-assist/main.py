from __future__ import annotations

from typing import List

from custom_types import Layer, Model, Target, CompilationResult
from engine import compile_model


def _demo_model() -> Model:
    """Construct a simple model used in several tests."""
    return Model(
        layers=[
            Layer(name="conv1", type="Conv", params={"filters": 32, "kernel": 3}),
            Layer(name="relu1", type="ReLU", params={}),
            Layer(name="dense1", type="Dense", params={"units": 128}),
            Layer(name="identity1", type="Identity", params={}),
            Layer(name="pool1", type="Pool", params={"size": 2}),
        ]
    )


def _simple_target() -> Target:
    """A mock accelerator supporting a small set of ops with defined costs."""
    return Target(
        name="SimpleAccelerator",
        supported_ops={"Conv", "ConvReLU", "Dense", "ReLU", "Pool"},
        instruction_cost={
            "Conv": 5,
            "ConvReLU": 6,  # fused op is cheaper than separate Conv+ReLU (5+2)
            "Dense": 4,
            "ReLU": 2,
            "Pool": 3,
        },
    )


def _run_basic_assertions() -> None:
    """Run deterministic unit‑test style assertions."""
    target = _simple_target()
    model = _demo_model()

    # Compile the model.
    result: CompilationResult = compile_model(model, target)

    # Expected instruction sequence after optimizations:
    # 1. ConvReLU (fused)
    # 2. Dense
    # 3. Pool
    expected_ops = ["ConvReLU", "Dense", "Pool"]
    assert [instr.op_type for instr in result.instructions] == expected_ops, "Instruction order mismatch"

    # Expected total cost: ConvReLU (6) + Dense (4) + Pool (3) = 13
    assert result.total_cost == 13, f"Unexpected total cost: {result.total_cost}"

    # Edge case: empty model yields zero cost and no instructions.
    empty_result = compile_model(Model(layers=[]), target)
    assert empty_result.instructions == [], "Empty model should produce no instructions"
    assert empty_result.total_cost == 0, "Empty model should have zero total cost"

    # Edge case: model containing an unsupported op should raise ValueError.
    unsupported_model = Model(
        layers=[Layer(name="unsupported", type="LSTM", params={})]
    )
    try:
        compile_model(unsupported_model, target)
        assert False, "Compilation should have failed for unsupported operation"
    except ValueError as exc:
        assert "does not support operation" in str(exc), "Unexpected error message"


def _demo_execution() -> None:
    """Demonstrate compilation output for a user‑visible run."""
    target = _simple_target()
    model = _demo_model()
    result = compile_model(model, target)

    print("Compiled Instructions:")
    for idx, instr in enumerate(result.instructions, start=1):
        print(f"{idx}. {instr.op_type} {instr.params}")

    print(f"Total estimated cost on target '{target.name}': {result.total_cost}")


if __name__ == "__main__":
    # Run internal verification suite.
    _run_basic_assertions()
    # Show a human‑readable demo.
    _demo_execution()
