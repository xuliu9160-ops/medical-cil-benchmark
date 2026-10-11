"""RE-MCIL package: remcil/memory.

A mechanism-free sampling container shared by every memory-based method. It
stores provenance-carrying records under one fixed total budget, proves
eligibility from the records themselves, and groups draws by tensor rank. What
to store, when to store it, and what to do with a draw are method decisions and
live on the method branches.
"""

from remcil.memory.record import (
    MemoryRecord,
    MemoryRecordError,
    assert_records_within_scope,
    records_from_batch,
)
from remcil.memory.reservoir import (
    DuplicateRecordError,
    MemoryBatch,
    MemoryDraw,
    MemoryError_,
    ReservoirMemory,
    UnknownDrawStream,
)

__all__ = [
    "MemoryRecord",
    "MemoryRecordError",
    "records_from_batch",
    "assert_records_within_scope",
    "ReservoirMemory",
    "MemoryBatch",
    "MemoryDraw",
    "MemoryError_",
    "DuplicateRecordError",
    "UnknownDrawStream",
]
