"""
core.py
---------

Reference implementation of a Compressed Sparse Row (CSR) matrix and an
optimized sparse matrix‑vector multiplication (SpMV) using Python's
standard‑library threading facilities.

The implementation is deterministic, type‑annotated, and includes
comprehensive error checking suitable for production use.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Sequence


class CSRMatrix:
    """
    Compressed Sparse Row (CSR) representation of a sparse matrix.

    Attributes
    ----------
    data : List[float]
        Non‑zero values of the matrix.
    indices : List[int]
        Column indices corresponding to each value in ``data``.
    indptr : List[int]
        Index pointers to ``data`` that start each row. Length is ``n_rows + 1``.
    shape : Tuple[int, int]
        Matrix dimensions ``(n_rows, n_cols)``.
    """

    __slots__ = ("data", "indices", "indptr", "shape")

    def __init__(
        self,
        data: List[float],
        indices: List[int],
        indptr: List[int],
        shape: Tuple[int, int],
    ) -> None:
        if len(indptr) != shape[0] + 1:
            raise ValueError("indptr length must be n_rows + 1")
        if len(data) != len(indices):
            raise ValueError("data and indices must have the same length")
        if indptr[-1] != len(data):
            raise ValueError("indptr last element must equal number of non‑zeros")
        self.data = data
        self.indices = indices
        self.indptr = indptr
        self.shape = shape

    @classmethod
    def from_dense(cls, dense: Sequence[Sequence[float]]) -> "CSRMatrix":
        """
        Build a CSRMatrix from a dense 2‑D sequence.

        Parameters
        ----------
        dense : Sequence[Sequence[float]]
            Row‑major dense representation.

        Returns
        -------
        CSRMatrix
        """
        n_rows = len(dense)
        n_cols = len(dense[0]) if n_rows else 0
        data: List[float] = []
        indices: List[int] = []
        indptr: List[int] = [0]

        for row in dense:
            if len(row) != n_cols:
                raise ValueError("All rows must have the same length")
            for col_idx, value in enumerate(row):
                if value != 0:
                    data.append(float(value))
                    indices.append(col_idx)
            indptr.append(len(data))

        return cls(data, indices, indptr, (n_rows, n_cols))

    def _row_range(self, start: int, end: int) -> Tuple[int, int]:
        """Return slice indices in ``data``/``indices`` for rows [start, end)."""
        return self.indptr[start], self.indptr[end]

    def matvec(self, x: Sequence[float], num_threads: int = 1) -> List[float]:
        """
        Multiply the CSR matrix by a dense vector ``x``.

        Parameters
        ----------
        x : Sequence[float]
            Vector of length ``n_cols``.
        num_threads : int, optional
            Number of worker threads (default is 1, i.e., serial execution).

        Returns
        -------
        List[float]
            Resulting vector of length ``n_rows``.

        Raises
        ------
        ValueError
            If dimensions are incompatible or ``num_threads`` is non‑positive.
        """
        n_rows, n_cols = self.shape
        if len(x) != n_cols:
            raise ValueError("Dimension mismatch: matrix columns vs vector length")
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")

        # Result buffer pre‑allocated for deterministic writes.
        result: List[float] = [0.0] * n_rows

        if num_threads == 1:
            # Serial path – simple and fast for small matrices.
            for row in range(n_rows):
                row_start, row_end = self._row_range(row, row + 1)
                acc = 0.0
                for idx in range(row_start, row_end):
                    acc += self.data[idx] * x[self.indices[idx]]
                result[row] = acc
            return result

        # Parallel path – split rows evenly across threads.
        # Compute chunk boundaries.
        rows_per_thread = (n_rows + num_threads - 1) // num_threads
        chunks = [
            (i, min(i + rows_per_thread, n_rows))
            for i in range(0, n_rows, rows_per_thread)
        ]

        def worker(row_range: Tuple[int, int]) -> Tuple[int, List[float]]:
            """Compute a slice of the result vector."""
            start_row, end_row = row_range
            slice_res: List[float] = [0.0] * (end_row - start_row)
            for local_row, row in enumerate(range(start_row, end_row)):
                row_start, row_end = self._row_range(row, row + 1)
                acc = 0.0
                for idx in range(row_start, row_end):
                    acc += self.data[idx] * x[self.indices[idx]]
                slice_res[local_row] = acc
            return start_row, slice_res

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker, cr) for cr in chunks]
            for fut in futures:
                start_row, slice_res = fut.result()
                result[start_row : start_row + len(slice_res)] = slice_res

        return result
