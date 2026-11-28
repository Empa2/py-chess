"""Magic bitboards, LERF (a1=0). Generate and save tables offline."""
from pathlib import Path
import numpy as np
from numba import njit

DIRECTIONS = {"rook": ((1,0),(-1,0),(0,1),(0,-1)), "bishop": ((1,1),(1,-1),(-1,1),(-1,-1))}
MASK64 = (1 << 64) - 1


def ray_attacks(sq, occupied, piece):
    """Slow independent reference; includes the first blocker."""
    r, f = divmod(sq, 8)
    attacks = 0
    for dr, df in DIRECTIONS[piece]:
        rr, ff = r+dr, f+df
        while 0 <= rr < 8 and 0 <= ff < 8:
            bit = 1 << (rr*8+ff)
            attacks |= bit
            if occupied & bit:
                break
            rr += dr
            ff += df
    return attacks


def relevant_mask(sq, piece):
    r,f = divmod(sq,8)
    mask = 0
    for dr,df in DIRECTIONS[piece]:
        rr,ff = r+dr,f+df
        while 0 <= rr+dr < 8 and 0 <= ff+df < 8:
            mask |= 1 << (rr*8+ff)
            rr += dr
            ff += df
    return mask


def occupancies(mask):
    """Enumerate all subsets of a relevant occupancy mask."""
    bits = [sq for sq in range(64) if mask >> sq & 1]
    result = np.zeros(1 << len(bits), dtype=np.uint64)
    for i in range(len(result)):
        occ = 0
        for j, sq in enumerate(bits):
            if i >> j & 1:
                occ |= 1 << sq
        result[i] = np.uint64(occ)
    return result


@njit
def _find_magic(occs, attacks, bits, seed, max_tries):
    """Sparse xorshift candidates; permit constructive collisions."""
    size = 1 << bits
    seen = np.zeros(size, dtype=np.uint64)
    stamps = np.zeros(size, dtype=np.int32)
    x = np.uint64(seed)
    for attempt in range(1, max_tries + 1):
        # Three independently advanced xorshift64 outputs.
        magic = np.uint64(0xffffffffffffffff)
        for _ in range(3):
            x ^= x >> 12
            x ^= x << 25
            x ^= x >> 27
            magic &= x * np.uint64(2685821657736338717)
        # Filter for useful high-bit mixing, standard heuristic.
        high = (occs[-1] * magic) >> np.uint64(56)
        count = 0
        while high:
            high &= high - np.uint64(1)
            count += 1
        if count < 5:
            continue
        good = True
        for i in range(len(occs)):
            idx = int((occs[i] * magic) >> np.uint64(64 - bits))
            if stamps[idx] != attempt:
                stamps[idx] = attempt
                seen[idx] = attacks[i]
            elif seen[idx] != attacks[i]:
                good = False
                break
        if good:
            return magic
    raise RuntimeError('Magic search exhausted: increase max_tries or change seed')


def generate(path=None, max_tries=20_000_000):
    """Run once offline and save compact table to .npz."""
    result = {}
    for piece in ("rook", "bishop"):
        masks = np.zeros(64,dtype=np.uint64)
        magics = np.zeros(64,dtype=np.uint64)
        shifts = np.zeros(64,dtype=np.uint8)
        offsets = np.zeros(64,dtype=np.int32)
        chunks=[]
        offset=0
        for sq in range(64):
            mask = relevant_mask(sq,piece)
            occs = occupancies(mask)
            atk = np.array([ray_attacks(sq,int(o),piece) for o in occs], dtype=np.uint64)
            bits = mask.bit_count()
            magic = _find_magic(occs, atk, bits, np.uint64(0x9e3779b97f4a7c15 ^ (sq*7919) ^ (1 if piece=='rook' else 2)), max_tries)
            table = np.zeros(1 << bits,dtype=np.uint64)
            filled = np.zeros(1 << bits,dtype=np.bool_)
            for o,a in zip(occs,atk):
                idx = ((int(o)*int(magic)) & MASK64) >> (64-bits)
                if filled[idx]:
                    assert table[idx] == a
                else:
                    filled[idx] = True
                    table[idx] = a
            masks[sq] = mask
            magics[sq] = magic
            shifts[sq] = 64-bits
            offsets[sq] = offset
            offset += len(table)
            chunks.append(table)
        for name, arr in [("masks",masks),("magics",magics),("shifts",shifts),("offsets",offsets),("table",np.concatenate(chunks))]:
            result[piece+'_'+name] = arr
    if path is not None:
        np.savez_compressed(path, **result)
    return result


def load(path=None):
    if path is None:
        path = Path(__file__).with_name('magic_tables.npz')
    if not Path(path).exists():
        raise FileNotFoundError(f'Generate magic tables first: python -m engine.magic (missing {path})')
    with np.load(path) as data:
        return tuple(data[p+"_"+name] for p in ('rook','bishop') for name in ('masks','magics','shifts','offsets','table'))


# Runtime uses globals for Numba constant lookup.
# Deliberately load only if the generated data file already exists.
_DATA_PATH = Path(__file__).with_name('magic_tables.npz')
if _DATA_PATH.exists():
    (ROOK_MASKS, ROOK_MAGICS, ROOK_SHIFTS, ROOK_OFFSETS, ROOK_TABLE,
     BISHOP_MASKS, BISHOP_MAGICS, BISHOP_SHIFTS, BISHOP_OFFSETS, BISHOP_TABLE) = load(_DATA_PATH)

    @njit(inline='always')
    def rook_attacks(sq, occupied):
        idx = ((occupied & ROOK_MASKS[sq]) * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq]
        return ROOK_TABLE[ROOK_OFFSETS[sq] + np.int64(idx)]

    @njit(inline='always')
    def bishop_attacks(sq, occupied):
        idx = ((occupied & BISHOP_MASKS[sq]) * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq]
        return BISHOP_TABLE[BISHOP_OFFSETS[sq] + np.int64(idx)]

    @njit(inline='always')
    def queen_attacks(sq, occupied):
        return rook_attacks(sq,occupied) | bishop_attacks(sq,occupied)

if __name__ == '__main__':
    import time
    t=time.perf_counter()
    generate(_DATA_PATH)
    print(f'Generated magic_tables.npz in {time.perf_counter()-t:.2f} s')
