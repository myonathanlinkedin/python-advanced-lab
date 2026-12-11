from __future__ import annotations
from typing import Callable, Dict, List, Tuple, Any


class ISA:
    """
    Represents a simple Instruction Set Architecture (ISA) where each operation
    name maps to a binary callable implementing the semantics of that operation.
    """

    def __init__(self, name: str, ops: Dict[str, Callable[[Any, Any], Any]]) -> None:
        self.name = name
        self._ops = ops

    def execute(self, op_name: str, a: Any, b: Any) -> Any:
        """
        Execute a binary operation defined by the ISA.

        Raises:
            KeyError: If the operation name is not defined for this ISA.
        """
        if op_name not in self._ops:
            raise KeyError(f"Operation '{op_name}' not defined for ISA '{self.name}'.")
        return self._ops[op_name](a, b)


class Kernel:
    """
    A tiny DSL for a sequence of binary operations.
    Each instruction is a tuple:
        (op_name, dest_register, src_register1, src_register2)
    """

    def __init__(self, instructions: List[Tuple[str, str, str, str]]) -> None:
        self.instructions = instructions

    def run(self, isa: ISA, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the kernel on a given ISA with initial register values.

        Returns:
            A dictionary mapping register names to their final values.
        """
        registers: Dict[str, Any] = dict(inputs)  # shallow copy
        for op_name, dest, src1, src2 in self.instructions:
            if src1 not in registers or src2 not in registers:
                raise KeyError(
                    f"Source registers '{src1}' or '{src2}' not initialized before operation '{op_name}'."
                )
            a = registers[src1]
            b = registers[src2]
            registers[dest] = isa.execute(op_name, a, b)
        return registers


class VerificationError(Exception):
    """Raised when verification across ISAs fails."""


class Verifier:
    """
    Verifies that a Kernel yields identical (or within tolerance) results across
    a collection of ISAs for a given set of input registers.
    """

    def __init__(
        self,
        isas: List[ISA],
        kernel: Kernel,
        tolerance: float = 1e-9,
    ) -> None:
        if not isas:
            raise ValueError("At least one ISA must be provided for verification.")
        self.isas = isas
        self.kernel = kernel
        self.tolerance = tolerance

    def _compare_values(self, a: Any, b: Any) -> bool:
        if isinstance(a, float) and isinstance(b, float):
            return abs(a - b) <= self.tolerance
        return a == b

    def verify(self, inputs: Dict[str, Any]) -> bool:
        """
        Run the kernel on each ISA and ensure all final register states agree.

        Returns:
            True if verification succeeds.

        Raises:
            VerificationError: If any discrepancy is found.
        """
        results: List[Dict[str, Any]] = []
        for isa in self.isas:
            result = self.kernel.run(isa, inputs)
            results.append(result)

        reference = results[0]
        for idx, other in enumerate(results[1:], start=1):
            isa_ref = self.isas[0].name
            isa_cur = self.isas[idx].name
            # Ensure both dictionaries have the same key set
            if reference.keys() != other.keys():
                missing = reference.keys() - other.keys()
                extra = other.keys() - reference.keys()
                msg_parts = []
                if missing:
                    msg_parts.append(f"missing registers {missing}")
                if extra:
                    msg_parts.append(f"extra registers {extra}")
                raise VerificationError(
                    f"Register set mismatch between ISA '{isa_ref}' and '{isa_cur}': "
                    + ", ".join(msg_parts)
                )
            # Compare each register value
            for reg in reference:
                if not self._compare_values(reference[reg], other[reg]):
                    raise VerificationError(
                        f"Value mismatch for register '{reg}' between ISA '{isa_ref}' "
                        f"({reference[reg]}) and ISA '{isa_cur}' ({other[reg]})."
                    )
        return True
