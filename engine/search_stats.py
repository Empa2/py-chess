"""Lightweight search counters for the Numba search engine.

Only a NumPy int64 array is passed into JIT-compiled search functions.
The SearchStats dataclass is constructed in Python when reporting results.
"""
from dataclasses import dataclass
import numpy as np

NODES = 0
QNODES = 1
EVAL_CALLS = 2
TT_PROBES = 3
TT_HITS = 4
TT_CUTOFFS = 5
BETA_CUTOFFS = 6
FIRST_MOVE_CUTOFFS = 7
LEGAL_MOVES_SEARCHED = 8
STATS_COUNT = 9


@dataclass
class SearchStats:
    # Cumulative counts (from the beginning of iterative deepening).
    nodes: int = 0
    qnodes: int = 0
    eval_calls: int = 0
    tt_probes: int = 0
    tt_hits: int = 0
    tt_cutoffs: int = 0
    beta_cutoffs: int = 0
    first_move_cutoffs: int = 0
    legal_moves_searched: int = 0
    depth: int = 0
    elapsed: float = 0.0
    nps: int = 0

    @property
    def total_nodes(self):
        return self.nodes + self.qnodes

    @property
    def tt_hit_rate(self):
        return self.tt_hits / self.tt_probes if self.tt_probes else 0.0

    @property
    def first_move_cutoff_rate(self):
        return self.first_move_cutoffs / self.beta_cutoffs if self.beta_cutoffs else 0.0


def create_stats():
    return np.zeros(STATS_COUNT, dtype=np.int64)


def get_stats(raw, depth=0, elapsed=0.0):
    """Take a snapshot of the mutable JIT counters."""
    elapsed = float(elapsed)
    return SearchStats(
        nodes=int(raw[NODES]),
        qnodes=int(raw[QNODES]),
        eval_calls=int(raw[EVAL_CALLS]),
        tt_probes=int(raw[TT_PROBES]),
        tt_hits=int(raw[TT_HITS]),
        tt_cutoffs=int(raw[TT_CUTOFFS]),
        beta_cutoffs=int(raw[BETA_CUTOFFS]),
        first_move_cutoffs=int(raw[FIRST_MOVE_CUTOFFS]),
        legal_moves_searched=int(raw[LEGAL_MOVES_SEARCHED]),
        depth=int(depth),
        elapsed=elapsed,
        nps=int((int(raw[NODES]) + int(raw[QNODES])) / elapsed) if elapsed > 0 else 0,
    )
