"""EPD-based Perft regression tests.

Copy perft EPD files into tests/data/perft/ (no archives necessary).
Supported: six-field FEN or four-field EPD, followed by `; D1 N; D2 N` etc.
Also tolerates extra whitespace, UTF-8 BOM, and trailing NUL bytes.

Profiles through environment variables (set before invoking pytest):
  PERFT_MODE=quick   default: all classic depths <= 3, selected Marcel <= 2
  PERFT_MODE=full    all suites, all reference depths <= 4, up to 250000 nodes
  PERFT_MODE=stress  all suites, depths <= 6, up to 5000000 nodes
  PERFT_MAX_NODES=...   override per-case reference-node cutoff
  PERFT_MAX_DEPTH=...   override per-case maximum reference depth

`full`/`stress` can take a long time with thousands of positions. Perft
D4-only suites are not checked at a shallower depth without trusted counts.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from engine.board import START_FEN, load_fen
from engine.perft import perft, perft_divide, perft_fen

DATA_DIR = Path(__file__).resolve().parent / "data" / "perft"
DEPTH_OP = re.compile(r"^D(\d+)\s+([0-9]+)$", re.IGNORECASE)

# The three profiles mainly control how many positions/depths are exercised.
SETTINGS = {
    "quick":  (3, 300_000),
    "full":   (4, 250_000),
    "stress": (6, 5_000_000),
}


def parse_epd_line(line, source="<unknown>", line_no=0):
    """Return (fen, {depth: count}) or None for blank/comment-only lines."""
    line = line.replace("\x00", "").lstrip("\ufeff").strip()
    if not line or line.startswith(("#", "//")):
        return None

    sections = [s.strip() for s in line.split(";")]
    head = sections[0].split()
    if len(head) == 4:  # EPD's four-field position -> six-field FEN
        head += ["0", "1"]
    elif len(head) != 6:
        raise ValueError(f"{source}:{line_no}: invalid 4/6-field FEN: {sections[0]!r}")
    fen = " ".join(head)

    counts = {}
    for field in sections[1:]:
        match = DEPTH_OP.fullmatch(field)
        if match:
            depth, nodes = map(int, match.groups())
            if depth in counts and counts[depth] != nodes:
                raise ValueError(f"{source}:{line_no}: conflicting D{depth} counts")
            counts[depth] = nodes
    # Not every EPD file is a perft file; ignore rows without Dn references.
    return (fen, counts) if counts else None


def read_perft_file(path):
    """Yield (source, line_number, fen, depth, expected_nodes)."""
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            parsed = parse_epd_line(line, str(path), line_no)
            if parsed is None:
                continue
            fen, counts = parsed
            for depth, expected in sorted(counts.items()):
                yield path.name, line_no, fen, depth, expected


def iter_cases(mode="quick", max_depth=None, max_nodes=None):
    """Yield selected cases, de-duplicating by full FEN and depth.

    If two files disagree on the same FEN+depth, fail rather than silently
    choosing a reference count.
    """
    if mode not in SETTINGS:
        raise ValueError(f"PERFT_MODE must be one of {tuple(SETTINGS)}")
    default_depth, default_nodes = SETTINGS[mode]
    limit_depth = default_depth if max_depth is None else int(max_depth)
    limit_nodes = default_nodes if max_nodes is None else int(max_nodes)
    if limit_depth < 0 or limit_nodes < 0:
        raise ValueError("Depth/node limits must be nonnegative")

    paths = sorted(DATA_DIR.glob("*.epd"))
    if not paths:
        raise FileNotFoundError(f"No .epd files in {DATA_DIR}")

    seen = {}
    for path in paths:
        # Keep quick runs fast but still exercise the entire classic suite.
        # Other large suites are used more extensively in full/stress.
        n_positions = 0
        last_line = -1
        for source, line, fen, depth, expected in read_perft_file(path):
            # Each line can have multiple Dn references; count it only once.
            if line != last_line:
                n_positions += 1
                last_line = line
            if mode == "quick" and path.name != "perftsuite.epd" and n_positions > 32:
                continue
            if depth > limit_depth or expected > limit_nodes:
                continue
            key = (fen, depth)
            current = seen.get(key)
            if current is not None:
                if current[0] != expected:
                    raise ValueError(
                        f"Conflicting perft references for {fen}, depth {depth}: "
                        f"{current} vs {(expected, source, line)}"
                    )
                continue
            seen[key] = expected, source, line
            yield source, line, fen, depth, expected


def collected_cases():
    mode = os.getenv("PERFT_MODE", "quick").lower()
    max_depth = os.getenv("PERFT_MAX_DEPTH")
    max_nodes = os.getenv("PERFT_MAX_NODES")
    return list(iter_cases(mode, max_depth, max_nodes))


@pytest.mark.parametrize("depth,expected", [
    (0, 1), (1, 20), (2, 400), (3, 8902), (4, 197281)
])
def test_start_position(depth, expected):
    assert perft_fen(START_FEN, depth) == expected


def test_start_divide_depth_2():
    divide = perft_divide(*load_fen(START_FEN), 2)
    assert len(divide) == 20
    assert all(nodes == 20 for nodes in divide.values())
    assert sum(divide.values()) == 400


@pytest.mark.parametrize(
    "source,line,fen,depth,expected",
    collected_cases(),
    ids=lambda value: str(value)[:70],
)
def test_epd_perft(source, line, fen, depth, expected):
    pieces, occupancy, state = load_fen(fen)
    before = (pieces.copy(), occupancy.copy(), state.copy())
    actual = perft(pieces, occupancy, state, depth)
    assert np.array_equal(pieces, before[0]), f"Pieces not restored: {source}:{line}"
    assert np.array_equal(occupancy, before[1]), f"Occupancy not restored: {source}:{line}"
    assert np.array_equal(state, before[2]), f"State not restored: {source}:{line}"
    assert actual == expected, (
        f"{source}:{line} depth={depth}\nFEN: {fen}\n"
        f"expected={expected:,} actual={actual:,}\n"
        f"To debug: perft_divide_fen({fen!r}, {depth})"
    )


def test_parser_handles_nulls_and_four_field_epd():
    test = "8/8/8/8/8/8/4k3/4K3 w - -; D1 5; D2 15\x00"
    fen, counts = parse_epd_line(test)
    assert fen.endswith(" 0 1")
    assert counts == {1: 5, 2: 15}
