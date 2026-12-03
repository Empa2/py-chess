"""Run from project root: python -m unittest tests.test_uci_smoke (or pytest)."""
import unittest
from engine.board import START_FEN
from uci import apply_uci_moves, parse_position, parse_go


class UCITests(unittest.TestCase):
    def test_startpos(self):
        self.assertEqual(parse_position('position startpos')[0], START_FEN)

    def test_moves(self):
        fen, _ = parse_position('position startpos moves e2e4 e7e5 g1f3 b8c6')
        self.assertEqual(fen.split()[1], 'w')
        self.assertTrue(fen.startswith('r1bqkbnr/'))

    def test_illegal_move(self):
        with self.assertRaises(ValueError):
            apply_uci_moves(START_FEN, ['e2e5'])

    def test_fen(self):
        fen = '7k/8/8/8/8/8/8/K7 w - - 0 1'
        self.assertEqual(parse_position('position fen ' + fen)[0], fen)

    def test_go(self):
        self.assertEqual(parse_go('go depth 7', START_FEN), (7, None))
        self.assertEqual(parse_go('go movetime 1500', START_FEN)[1], 1.5)


if __name__ == '__main__':
    unittest.main()
