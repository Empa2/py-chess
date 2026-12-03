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
PVS_NULL_WINDOW_SEARCHES = 9
PVS_RESEARCHES = 10
ASPIRATION_FAIL_LOW = 11
ASPIRATION_FAIL_HIGH = 12
ASPIRATION_RESEARCHES = 13
ASPIRATION_ROOT_SEARCHES = 14
Q_STAND_PAT_CUTOFFS = 15
Q_BETA_CUTOFFS = 16
QUIET_BETA_CUTOFFS = 17
KILLER_BETA_CUTOFFS = 18
HISTORY_BETA_CUTOFFS = 19
Q_DELTA_ELIGIBLE = 20
Q_DELTA_MARGIN_FAIL = 21
Q_DELTA_CHECK_EXEMPT = 22
Q_DELTA_PRUNED = 23
NMP_ATTEMPTS = 24
NMP_SKIPPED_MATERIAL = 25
NMP_SKIPPED_STATIC = 26
NMP_FAIL_HIGH = 27
NMP_VERIFICATIONS = 28
NMP_VERIFICATION_REJECTS = 29
NMP_CUTOFFS = 30
LMR_ELIGIBLE = 31
LMR_REDUCTIONS = 32
LMR_FAIL_LOW = 33
LMR_RESEARCHES = 34
LMR_RESEARCH_FAIL_HIGH = 35
LMR_RESEARCH_REJECTS = 36
LMR_SKIPPED_CHECK = 37
LMR_SKIPPED_TACTICAL = 38
LMR_SKIPPED_PRIORITY = 39
LMR_REDUCTION_1 = 40
LMR_REDUCTION_2 = 41
Q_SEE_ELIGIBLE = 42
Q_SEE_BELOW = 43
Q_SEE_CHECK_EXEMPT = 44
Q_SEE_ENDGAME_EXEMPT = 45
Q_SEE_PRUNED = 46
RFP_ATTEMPTS = 47
RFP_CUTOFFS = 48
RFP_SKIPPED_MATERIAL = 49
RFP_STALEMATES = 50
FP_ATTEMPTS = 51
FP_ELIGIBLE = 52
FP_CHECK_EXEMPT = 53
FP_PRUNED = 54
NODE_LIMIT = 55  # Internal control slot; zero means unlimited.
STATS_COUNT = 56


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
    pvs_null_window_searches: int = 0
    pvs_researches: int = 0
    aspiration_fail_low: int = 0
    aspiration_fail_high: int = 0
    aspiration_researches: int = 0
    aspiration_root_searches: int = 0
    q_stand_pat_cutoffs: int = 0
    q_beta_cutoffs: int = 0
    quiet_beta_cutoffs: int = 0
    killer_beta_cutoffs: int = 0
    history_beta_cutoffs: int = 0
    q_delta_eligible: int = 0
    q_delta_margin_fail: int = 0
    q_delta_check_exempt: int = 0
    q_delta_pruned: int = 0
    nmp_attempts: int = 0
    nmp_skipped_material: int = 0
    nmp_skipped_static: int = 0
    nmp_fail_high: int = 0
    nmp_verifications: int = 0
    nmp_verification_rejects: int = 0
    nmp_cutoffs: int = 0
    lmr_eligible: int = 0
    lmr_reductions: int = 0
    lmr_fail_low: int = 0
    lmr_researches: int = 0
    lmr_research_fail_high: int = 0
    lmr_research_rejects: int = 0
    lmr_skipped_check: int = 0
    lmr_skipped_tactical: int = 0
    lmr_skipped_priority: int = 0
    lmr_reduction_1: int = 0
    lmr_reduction_2: int = 0
    q_see_eligible: int = 0
    q_see_below: int = 0
    q_see_check_exempt: int = 0
    q_see_endgame_exempt: int = 0
    q_see_pruned: int = 0
    rfp_attempts: int = 0
    rfp_cutoffs: int = 0
    rfp_skipped_material: int = 0
    rfp_stalemates: int = 0
    fp_attempts: int = 0
    fp_eligible: int = 0
    fp_check_exempt: int = 0
    fp_pruned: int = 0
    depth: int = 0
    elapsed: float = 0.0
    nps: int = 0

    @property
    def lmr_research_rate(self):
        return self.lmr_researches / self.lmr_reductions if self.lmr_reductions else 0.0

    @property
    def lmr_reject_rate(self):
        return self.lmr_research_rejects / self.lmr_researches if self.lmr_researches else 0.0

    @property
    def qnode_ratio(self):
        return self.qnodes / self.total_nodes if self.total_nodes else 0.0

    @property
    def pvs_research_rate(self):
        return self.pvs_researches / self.pvs_null_window_searches if self.pvs_null_window_searches else 0.0

    @property
    def aspiration_failures(self):
        return self.aspiration_fail_low + self.aspiration_fail_high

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
        pvs_null_window_searches=int(raw[PVS_NULL_WINDOW_SEARCHES]),
        pvs_researches=int(raw[PVS_RESEARCHES]),
        aspiration_fail_low=int(raw[ASPIRATION_FAIL_LOW]),
        aspiration_fail_high=int(raw[ASPIRATION_FAIL_HIGH]),
        aspiration_researches=int(raw[ASPIRATION_RESEARCHES]),
        aspiration_root_searches=int(raw[ASPIRATION_ROOT_SEARCHES]),
        q_stand_pat_cutoffs=int(raw[Q_STAND_PAT_CUTOFFS]),
        q_beta_cutoffs=int(raw[Q_BETA_CUTOFFS]),
        quiet_beta_cutoffs=int(raw[QUIET_BETA_CUTOFFS]),
        killer_beta_cutoffs=int(raw[KILLER_BETA_CUTOFFS]),
        history_beta_cutoffs=int(raw[HISTORY_BETA_CUTOFFS]),
        q_delta_eligible=int(raw[Q_DELTA_ELIGIBLE]),
        q_delta_margin_fail=int(raw[Q_DELTA_MARGIN_FAIL]),
        q_delta_check_exempt=int(raw[Q_DELTA_CHECK_EXEMPT]),
        q_delta_pruned=int(raw[Q_DELTA_PRUNED]),
        nmp_attempts=int(raw[NMP_ATTEMPTS]),
        nmp_skipped_material=int(raw[NMP_SKIPPED_MATERIAL]),
        nmp_skipped_static=int(raw[NMP_SKIPPED_STATIC]),
        nmp_fail_high=int(raw[NMP_FAIL_HIGH]),
        nmp_verifications=int(raw[NMP_VERIFICATIONS]),
        nmp_verification_rejects=int(raw[NMP_VERIFICATION_REJECTS]),
        nmp_cutoffs=int(raw[NMP_CUTOFFS]),
        lmr_eligible=int(raw[LMR_ELIGIBLE]),
        lmr_reductions=int(raw[LMR_REDUCTIONS]),
        lmr_fail_low=int(raw[LMR_FAIL_LOW]),
        lmr_researches=int(raw[LMR_RESEARCHES]),
        lmr_research_fail_high=int(raw[LMR_RESEARCH_FAIL_HIGH]),
        lmr_research_rejects=int(raw[LMR_RESEARCH_REJECTS]),
        lmr_skipped_check=int(raw[LMR_SKIPPED_CHECK]),
        lmr_skipped_tactical=int(raw[LMR_SKIPPED_TACTICAL]),
        lmr_skipped_priority=int(raw[LMR_SKIPPED_PRIORITY]),
        lmr_reduction_1=int(raw[LMR_REDUCTION_1]),
        lmr_reduction_2=int(raw[LMR_REDUCTION_2]),
        q_see_eligible=int(raw[Q_SEE_ELIGIBLE]),
        q_see_below=int(raw[Q_SEE_BELOW]),
        q_see_check_exempt=int(raw[Q_SEE_CHECK_EXEMPT]),
        q_see_endgame_exempt=int(raw[Q_SEE_ENDGAME_EXEMPT]),
        q_see_pruned=int(raw[Q_SEE_PRUNED]),
        rfp_attempts=int(raw[RFP_ATTEMPTS]),
        rfp_cutoffs=int(raw[RFP_CUTOFFS]),
        rfp_skipped_material=int(raw[RFP_SKIPPED_MATERIAL]),
        rfp_stalemates=int(raw[RFP_STALEMATES]),
        fp_attempts=int(raw[FP_ATTEMPTS]),
        fp_eligible=int(raw[FP_ELIGIBLE]),
        fp_check_exempt=int(raw[FP_CHECK_EXEMPT]),
        fp_pruned=int(raw[FP_PRUNED]),
        depth=int(depth),
        elapsed=elapsed,
        nps=int((int(raw[NODES]) + int(raw[QNODES])) / elapsed) if elapsed > 0 else 0,
    )
