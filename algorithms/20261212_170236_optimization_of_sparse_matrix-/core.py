"""
core.py
---------

Reference implementation of a Compressed Sparse Row (CSR) matrix with
sequential and multithreaded sparse matrix‑vector multiplication (SpMV).

The implementation uses only the Python standard library and is fully
type‑annotated, deterministic and unit‑testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Iterable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


Number = float  # alias for readability


def _validate_vector(vec: Sequence[Number], expected_len: int, name: str) -> None:
    if len(vec) != expected_len:
        raise ValueError(f"{name} length {len(vec)} does not match expected {expected_len}")


@dataclass(frozen=True)
class CSRMatrix:
    """
    Immutable CSR matrix.

    Attributes
    ----------
    data : List[float]
        Non‑zero values.
    indices : List[int]
        Column indices corresponding to each value in ``data``.
    indptr : List[int]
        Row pointer; ``indptr[i]`` is the start index in ``data`` for row ``i``.
    shape : Tuple[int, int]
        Matrix dimensions (rows, cols).
    """
    data: List[Number]
    indices: List[int]
    indptr: List[int]
    shape: Tuple[int, int]

    def __post_init__(self) -> None:
        rows, cols = self.shape
        if len(self.indptr) != rows + 1:
            raise ValueError("indptr length must be rows + 1")
        if len(self.data) != len(self.indices):
            raise ValueError("data and indices must have the same length")
        if self.indptr[-1] != len(self.data):
            raise ValueError("indptr last element must equal number of non‑zeros")
        # Validate column indices range
        for col in self.indices:
            if not (0 <= col < cols):
                raise ValueError(f"column index {col} out of bounds for {cols} columns")

    @classmethod
    def from_dense(cls, dense: Sequence[Sequence[Number]]) -> "CSRMatrix":
        """Construct CSR from a dense 2‑D sequence."""
        rows = len(dense)
        cols = len(dense[0]) if rows else 0
        data: List[Number] = []
        indices: List[int] = []
        indptr: List[int] = [0]

        for r, row in enumerate(dense):
            if len(row) != cols:
                raise ValueError(f"Inconsistent column count in row {r}")
            for c, val in enumerate(row):
                if val != 0:
                    data.append(float(val))
                    indices.append(c)
            indptr.append(len(data))

        return cls(data, indices, indptr, (rows, cols))

    @classmethod
    def from_coo(
        cls,
        rows: Iterable[int],
        cols: Iterable[int],
        values: Iterable[Number],
        shape: Tuple[int, int],
    ) -> "CSRMatrix":
        """Construct CSR from COO format (row, col, value) iterables."""
        rows_list = list(rows)
        cols_list = list(cols)
        vals_list = [float(v) for v in values]

        if not (len(rows_list) == len(cols_list) == len(vals_list)):
            raise ValueError("COO arrays must have equal length")

        # Sort by (row, col) to satisfy CSR ordering
        order = sorted(range(len(rows_list)), key=lambda i: (rows_list[i], cols_list[i]))
        rows_sorted = [rows_list[i] for i in order]
        cols_sorted = [cols_list[i] for i in order]
        vals_sorted = [vals_list[i] for i in order]

        data: List[Number] = []
        indices: List[int] = []
        indptr: List[int] = [0]
        current_row = 0
        for r, c, v in zip(rows_sorted, cols_sorted, vals_sorted):
            if not (0 <= r < shape[0]) or not (0 <= c < shape[1]):
                raise ValueError("COO entry out of bounds")
            while current_row < r:
                indptr.append(len(data))
                current_row += 1
            data.append(v)
            indices.append(c)
        # Fill remaining rows
        while len(indptr) < shape[0] + 1:
            indptr.append(len(data))

        return cls(data, indices, indptr, shape)

    def _row_range(self, row: int) -> Tuple[int, int]:
        """Return slice indices in data/indices for a given row."""
        start = self.indptr[row]
        end = self.indptr[row + 1]
        return start, end

    def matvec(self, x: Sequence[Number]) -> List[Number]:
        """Sequential sparse matrix‑vector multiplication."""
        rows, cols = self.shape
        _validate_vector(x, cols, "input vector")
        result: List[Number] = [0.0] * rows
        for r in range(rows):
            start, end = self._row_range(r)
            row_sum = 0.0
            for idx in range(start, end):
                row_sum += self.data[idx] * x[self.indices[idx]]
            result[r] = row_sum
        return result

    def matvec_parallel(
        self,
        x: Sequence[Number],
        num_threads: Optional[int] = None,
    ) -> List[Number]:
        """
        Multithreaded SpMV using ThreadPoolExecutor.

        Parameters
        ----------
        x : Sequence[Number]
            Dense vector to multiply.
        num_threads : Optional[int]
            Desired number of worker threads; defaults to min(32, rows).

        Returns
        -------
        List[Number]
            Resulting dense vector.
        """
        rows, cols = self.shape
        _validate_vector(x, cols, "input vector")
        if rows == 0:
            return []

        max_workers = num_threads or min(32, rows)
        result: List[Number] = [0.0] * rows

        def worker(row_range: Tuple[int, int]) -> Tuple[int, List[Number]]:
            """Compute a contiguous block of rows."""
            start_row, end_row = row_range
            block = [0.0] * (end_row - start_row)
            for local_r, r in enumerate(range(start_row, end_row)):
                s, e = self._row_range(r)
                acc = 0.0
                for idx in range(s, e):
                    acc += self.data[idx] * x[self.indices[idx]]
                block[local_r] = acc
            return start_row, block

        # Partition rows evenly among workers
        chunk = (rows + max_workers - 1) // max_workers
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for i in range(0, rows, chunk):
                futures.append(executor.submit(worker, (i, min(i + chunk, rows))))

            for fut in as_completed(futures):
                start_row, block = fut.result()
                result[start_row : start_row + len(block)] = block

        return result

    def __mul__(self, other: Sequence[Number]) -> List[Number]:
        """Convenient ``matrix * vector`` syntax (sequential)."""
        return self.matvec(other)

    def __rmul__(self, other: Sequence[Number]) -> List[Number]:
        """Support ``vector * matrix`` as a dot product (delegates to matvec)."""
        return self.matvec(other)
