"""peersearch: vector search for peer firms from 10-K business descriptions."""

import os as _os

# torch and faiss each ship their own OpenMP runtime; on macOS loading both in one process aborts
# with "OMP: Error #15" unless this is set. Tokenizer threads also fight with FAISS threads.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
