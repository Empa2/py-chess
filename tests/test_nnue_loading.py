from engine.nnue import load_nnue

def test_nnue_loading():
    path = (
        r"C:\Users\Emil\Desktop\py-chess\bullet"
        r"\checkpoints\nnue_128_v1-10\quantised.bin"
    )

    l0w, l0b, l1w, l1b = load_nnue(path)

    assert l0w.shape == (768, 128)
    assert l0b.shape == (128,)
    assert l1w.shape == (256,)

    print("NNUE loaded successfully!")