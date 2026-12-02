"""A tiny stand-in for a language model, for tests of the harness. It reads a prompt and writes new tokens, for a
batch of requests at once.

The prompt and the seed give the token ids of each request. The model has ``LAYERS`` layers on float32 hidden states.
A layer computes in float16, so a change of the order of the additions changes the rounding. The output of a case is
the scores of every token of the vocabulary at each new token of each request: the scores that chose the new tokens.

``generate`` is the chain of ``start``, ``layer`` and ``scores``. ``start`` chooses the new tokens and gives the hidden
states of the whole text before the first layer, ``layer`` gives the hidden states after one layer, and ``scores``
gives the scores of the new tokens from the hidden states after the last layer.
"""

import hashlib

import numpy as np

VOCAB, WIDTH, LAYERS = 64, 32, 4


class Model:
    def __init__(self):
        rng = np.random.default_rng(7)
        self.embedding = rng.standard_normal((VOCAB, WIDTH)).astype(np.float32)
        self.weights = [(rng.standard_normal((WIDTH, WIDTH)) / np.sqrt(WIDTH)).astype(np.float32)
                        for _ in range(LAYERS)]
        self.head = (rng.standard_normal((WIDTH, VOCAB)) / np.sqrt(WIDTH)).astype(np.float32)

    def generate(self, prompt: str, seed: int, batch: int, prompt_tokens: int, new_tokens: int,
                 layers: int = LAYERS) -> np.ndarray:
        x = self.start(prompt, seed, batch, prompt_tokens, new_tokens, layers)
        for index in range(layers):
            x = self.layer(x, index)
        return self.scores(x, prompt_tokens)

    def start(self, prompt: str, seed: int, batch: int, prompt_tokens: int, new_tokens: int,
              layers: int = LAYERS) -> np.ndarray:
        """The hidden states before the first layer: float32, batch x (prompt_tokens + new_tokens - 1) x WIDTH. They
        hold the prompt and every new token but the last, each new token the one with the highest score."""
        key = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 2**32
        tokens = np.random.default_rng([key, seed]).integers(0, VOCAB, (batch, prompt_tokens))
        for _ in range(new_tokens - 1):
            x = self.embedding[tokens]
            for index in range(layers):
                x = self.layer(x, index)
            chosen = (x[:, -1:] @ self.head).argmax(axis=-1)
            tokens = np.concatenate([tokens, chosen], axis=1)
        return self.embedding[tokens]

    def layer(self, x: np.ndarray, index: int) -> np.ndarray:
        """The hidden states after layer ``index``, from those before it. Each position adds a mix of the mean of
        itself and the positions before it. Slow on purpose: it computes the whole text again for each new token."""
        weight = self.weights[index].astype(np.float16)
        count = np.arange(1, x.shape[1] + 1, dtype=np.float16)[:, None]
        for _ in range(4):  # the same layer, computed four times
            mean = np.cumsum(x.astype(np.float16), axis=1) / count
            out = x + np.tanh((mean @ weight).astype(np.float32))
            WORK[0] += x.shape[0] * x.shape[1]
        return out

    def scores(self, x: np.ndarray, prompt_tokens: int) -> np.ndarray:
        """The scores of the new tokens: float32, batch x new tokens x VOCAB, from the hidden states after the last
        layer. The position before each new token gives its scores."""
        return x[:, prompt_tokens - 1:] @ self.head


WORK = [0]  # how many hidden states of one position a layer has computed; the clock of the fake target
