"""
Training loop with Adam optimizer — built from scratch in raw NumPy.
No PyTorch, no autograd libraries.

Adam optimizer implements:
  m = beta1 * m + (1 - beta1) * g          (1st moment / momentum)
  v = beta2 * v + (1 - beta2) * g²         (2nd moment / RMSProp)
  m̂ = m / (1 - beta1^t)                    (bias correction)
  v̂ = v / (1 - beta2^t)                    (bias correction)
  θ = θ - lr * m̂ / (sqrt(v̂) + ε)
"""

import time
import numpy as np
from pathlib import Path

from model import GPT


class AdamOptimizer:
    def __init__(
        self,
        params: dict,
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params       = params
        self.lr           = lr
        self.beta1        = beta1
        self.beta2        = beta2
        self.eps          = eps
        self.weight_decay = weight_decay
        self.t            = 0
        # First and second moment estimates
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t   # bias correction factor
        bc2 = 1.0 - self.beta2 ** self.t

        for key, g in grads.items():
            if key not in self.params:
                continue
            # Weight decay applied to weights (not biases or norms)
            if self.weight_decay > 0 and self.params[key].ndim >= 2:
                g = g + self.weight_decay * self.params[key]

            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * g ** 2

            m_hat = self.m[key] / bc1
            v_hat = self.v[key] / bc2

            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def set_lr(self, lr: float):
        self.lr = lr


class Trainer:
    def __init__(
        self,
        model: GPT,
        corpus_path: str,
        weights_dir: str = "weights",
        lr: float = 3e-4,
        batch_size: int = 16,
        seq_len: int = 128,
    ):
        self.model       = model
        self.batch_size  = batch_size
        self.seq_len     = seq_len
        self.weights_dir = Path(weights_dir)
        self.weights_dir.mkdir(exist_ok=True)
        self.optim       = AdamOptimizer(model.p, lr=lr)
        self._tokens     = None
        self._corpus_path = corpus_path

    # ── Data preparation ──────────────────────────────────────────────────────

    def prepare(self, tokenizer):
        """Tokenize the entire corpus into a flat token array."""
        text = Path(self._corpus_path).read_text(encoding="utf-8")
        self._tokens = np.array(
            tokenizer.encode(text, add_bos=True, add_eos=True),
            dtype=np.int32,
        )
        return len(self._tokens)

    def _sample_batch(self) -> np.ndarray:
        """Sample a random batch of (batch_size, seq_len+1) token windows."""
        T    = len(self._tokens)
        idxs = np.random.randint(0, T - self.seq_len - 1, size=self.batch_size)
        return np.stack([
            self._tokens[i: i + self.seq_len + 1] for i in idxs
        ])

    # ── Training loop ─────────────────────────────────────────────────────────

    def train(
        self,
        steps: int = 500,
        log_every: int = 50,
        save_every: int = 200,
        progress_callback=None,   # called with (step, loss) if provided
    ):
        """
        Run the training loop for `steps` gradient update steps.
        Each step: sample batch → forward → loss → backward → Adam update.
        """
        assert self._tokens is not None, "Call prepare(tokenizer) first."

        losses = []
        t0 = time.time()

        for step in range(1, steps + 1):
            batch = self._sample_batch()         # (B, T+1)

            # Forward + loss + backward
            loss, logits, cache = self.model.loss(batch)
            grads = self.model.backward(batch, logits, cache)
            self.optim.step(grads)

            losses.append(loss)

            if step % log_every == 0:
                avg  = float(np.mean(losses[-log_every:]))
                elapsed = time.time() - t0
                msg = (
                    f"Step {step:>5}/{steps}  "
                    f"loss={avg:.4f}  "
                    f"perplexity={np.exp(avg):.1f}  "
                    f"{elapsed:.0f}s elapsed"
                )
                if progress_callback:
                    progress_callback(step, avg, msg)
                else:
                    print(msg)

            if step % save_every == 0:
                self._save(step)

        self._save(steps)
        return losses

    def _save(self, step: int):
        path = self.weights_dir / "model"
        self.model.save(str(path))
