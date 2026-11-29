from pathlib import Path

from engine.nnue import load_nnue


def test_nnue_loading():
    path = Path(__file__).resolve().parents[1] / "nets" / "nnue_128_v1.bin"

    l0w, l0b, l1w, l1b = load_nnue(path)

    assert l0w.shape == (768, 128)
    assert l0b.shape == (128,)
    assert l1w.shape == (256,)

    print("NNUE loaded successfully!")
