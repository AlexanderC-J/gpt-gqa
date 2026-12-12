"""Step 1: data and a character-level tokeniser.

The tokeniser maps each distinct character in the corpus to an integer id.
Vocabulary = the sorted set of characters, so it is deterministic.
"""
from pathlib import Path
import torch

DATA_PATH = Path(__file__).parent / "data" / "input.txt"


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string -> int
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # int -> string

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def load_data(val_frac: float = 0.1):
    text = DATA_PATH.read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(len(data) * (1 - val_frac))
    # Contiguous split (not random): val is the last 10% of the play text,
    # so it tests generalisation to unseen passages, not interleaved lines.
    return tok, data[:n], data[n:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, gen=None):
    """Sample batch_size random windows of length block_size.

    x = tokens[i : i+T], y = tokens[i+1 : i+T+1]
    So y[t] is the 'next character' target for every prefix x[:t+1]:
    one window gives T training examples at once.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


if __name__ == "__main__":
    tok, train, val = load_data()
    text = DATA_PATH.read_text(encoding="utf-8")
    print(f"characters in corpus: {len(text):,}")
    print(f"vocab size: {tok.vocab_size}")
    print(f"vocab: {''.join(tok.chars)!r}")
    print(f"train tokens: {len(train):,}  val tokens: {len(val):,}")

    s = "Hello, world!"
    ids = tok.encode(s)
    print(f"\nencode({s!r}) -> {ids}")
    print(f"decode(...)   -> {tok.decode(ids)!r}")
    assert tok.decode(tok.encode(text[:5000])) == text[:5000], "round-trip failed"

    g = torch.Generator().manual_seed(0)
    x, y = get_batch(train, block_size=8, batch_size=2, gen=g)
    print(f"\nbatch x shape {tuple(x.shape)}, y shape {tuple(y.shape)}")
    print("x[0]:", x[0].tolist(), "->", repr(tok.decode(x[0])))
    print("y[0]:", y[0].tolist(), "->", repr(tok.decode(y[0])))
    print("\nThe 8 (context -> target) examples hidden in row 0:")
    for t in range(8):
        print(f"  {tok.decode(x[0, : t + 1])!r:>12} -> {tok.decode([y[0, t]])!r}")

    # Baseline to beat: a model that knows nothing predicts uniformly.
    import math
    print(f"\nuniform-guess loss = ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f} nats")
