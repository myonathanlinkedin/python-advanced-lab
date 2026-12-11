import unittest
from typing import Dict, Any, Callable

from core import ISA, Kernel, Verifier, VerificationError


def _binary_op(op: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    """Helper to wrap a binary Python callable as an ISA operation."""
    return lambda a, b: op(a, b)


# Define a reference ISA using Python's built‑in arithmetic
reference_ops: Dict[str, Callable[[Any, Any], Any]] = {
    "add": _binary_op(lambda x, y: x + y),
    "sub": _binary_op(lambda x, y: x - y),
    "mul": _binary_op(lambda x, y: x * y),
    "div": _binary_op(lambda x, y: x / y),
}
reference_isa = ISA("reference", reference_ops)


# Define a faulty ISA that intentionally mis‑implements multiplication
faulty_ops = reference_ops.copy()
faulty_ops["mul"] = _binary_op(lambda x, y: x * y + 1)  # off‑by‑one bug
faulty_isa = ISA("faulty_mul", faulty_ops)


# Define an ISA missing an operation (to trigger KeyError)
incomplete_ops = {
    "add": _binary_op(lambda x, y: x + y),
    # 'mul' deliberately omitted
}
incomplete_isa = ISA("incomplete", incomplete_ops)


class TestRevoltaFramework(unittest.TestCase):
    def test_simple_addition_success(self) -> None:
        """A kernel with a single addition should verify across identical ISAs."""
        kernel = Kernel([("add", "c", "a", "b")])
        verifier = Verifier([reference_isa, reference_isa], kernel)
        inputs: Dict[str, Any] = {"a": 2, "b": 3}
        self.assertTrue(verifier.verify(inputs))

    def test_multi_instruction_success(self) -> None:
        """Kernel with add then mul should succeed when all ISAs are correct."""
        kernel = Kernel(
            [
                ("add", "tmp", "x", "y"),   # tmp = x + y
                ("mul", "z", "tmp", "w"),   # z = tmp * w
            ]
        )
        verifier = Verifier([reference_isa, reference_isa], kernel)
        inputs = {"x": 1, "y": 2, "w": 4}
        self.assertTrue(verifier.verify(inputs))

    def test_faulty_multiplication_detection(self) -> None:
        """Verification must fail when one ISA mis‑implements an operation."""
        kernel = Kernel(
            [
                ("add", "t", "a", "b"),
                ("mul", "out", "t", "c"),
            ]
        )
        verifier = Verifier([reference_isa, faulty_isa], kernel)
        inputs = {"a": 3, "b": 5, "c": 2}
        with self.assertRaises(VerificationError) as ctx:
            verifier.verify(inputs)
        self.assertIn("Value mismatch for register 'out'", str(ctx.exception))

    def test_missing_operation_raises(self) -> None:
        """Running a kernel on an ISA lacking a required operation should raise KeyError."""
        kernel = Kernel([("mul", "p", "a", "b")])
        verifier = Verifier([reference_isa, incomplete_isa], kernel)
        inputs = {"a": 2, "b": 3}
        with self.assertRaises(KeyError) as ctx:
            verifier.verify(inputs)
        self.assertIn("Operation 'mul' not defined", str(ctx.exception))

    def test_float_tolerance(self) -> None:
        """Floating point results must be compared within the specified tolerance."""
        # Create an ISA that introduces a tiny rounding error
        noisy_ops = reference_ops.copy()
        noisy_ops["div"] = _binary_op(lambda x, y: (x / y) * (1.0 + 1e-10))
        noisy_isa = ISA("noisy_div", noisy_ops)

        kernel = Kernel([("div", "q", "num", "den")])
        verifier = Verifier([reference_isa, noisy_isa], kernel, tolerance=1e-9)
        inputs = {"num": 1.0, "den": 3.0}
        # The discrepancy (≈3e-11) is below tolerance, so verification passes
        self.assertTrue(verifier.verify(inputs))

        # Tighten tolerance to force failure
        verifier_strict = Verifier([reference_isa, noisy_isa], kernel, tolerance=1e-12)
        with self.assertRaises(VerificationError):
            verifier_strict.verify(inputs)


if __name__ == "__main__":
    unittest.main()
