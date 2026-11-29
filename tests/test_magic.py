import numpy as np
from engine.magic import (
    rook_attacks, bishop_attacks, queen_attacks,
    ray_attacks, relevant_mask, occupancies,
)


def test_every_relevant_blocker_combination():
    for piece, get_attacks in (("rook", rook_attacks), ("bishop", bishop_attacks)):
        for square in range(64):
            for occupied in occupancies(relevant_mask(square, piece)):
                actual = int(get_attacks(square, occupied))
                expected = ray_attacks(square, int(occupied), piece)
                assert actual == expected, (piece, square, hex(int(occupied)))


def test_random_full_occupancy():
    rng = np.random.default_rng(42)
    for square in range(64):
        for _ in range(100):
            occ = rng.integers(0, 2**64, dtype=np.uint64)
            r = int(rook_attacks(square, occ))
            b = int(bishop_attacks(square, occ))
            assert r == ray_attacks(square, int(occ), "rook")
            assert b == ray_attacks(square, int(occ), "bishop")
            assert int(queen_attacks(square, occ)) == (r | b)

if __name__ == '__main__':
    test_every_relevant_blocker_combination()
    test_random_full_occupancy()
    print('Magic tests passed!')
