from typing import List, TypeVar, Generic, Sequence

T = TypeVar('T')

# A matrix is represented as a list of lists where each inner list is a row.
Matrix = List[List[T]]
