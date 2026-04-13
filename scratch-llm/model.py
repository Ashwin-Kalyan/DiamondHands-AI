"""
GPT-style transformer built entirely from scratch using only NumPy.
No PyTorch, no TensorFlow, no ML frameworks — just matrix math.

Architecture (pre-LayerNorm GPT):
  Token Embedding + Positional Embedding
  → N × [LayerNorm → MultiHeadAttention → Residual
         LayerNorm → MLP(GELU) → Residual]
  → LayerNorm
  → Linear (weight-tied to token embedding)
  → Softmax → token probabilities

Backprop is implemented manually for every operation.
"""

import json
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Low-level math primitives  (forward + backward)
# ─────────────────────────────────────────────────────────────────────────────

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    """Gaussian Error Linear Unit — used in GPT-2 MLP."""
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)
    ))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """d(GELU)/dx — needed for backprop through MLP."""
    c = np.sqrt(2.0 / np.pi)
    tanh_arg = c * (x + 0.044715 * x ** 3)
    tanh_val = np.tanh(tanh_arg)
    dtanh = 1.0 - tanh_val ** 2
    inner_deriv = c * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + tanh_val) + 0.5 * x * dtanh * inner_deriv


def layer_norm_fwd(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
):
    """
    Layer normalisation forward pass.
    Returns (y, cache) where cache holds what backprop needs.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    xhat = (x - mean) / np.sqrt(var + eps)
    y    = w * xhat + b
    return y, (x, xhat, mean, var, w, eps)


def layer_norm_bwd(dy: np.ndarray, cache):
    """Backprop through layer norm → returns dx, dw, db."""
    x, xhat, mean, var, w, eps = cache
    N = x.shape[-1]
    std_inv = 1.0 / np.sqrt(var + eps)

    dxhat = dy * w
    dvar  = (-0.5 * (dxhat * (x - mean)).sum(axis=-1, keepdims=True)
             * (var + eps) ** -1.5)
    dmean = ((-dxhat * std_inv).sum(axis=-1, keepdims=True)
             + dvar * (-2.0 * (x - mean)).mean(axis=-1, keepdims=True))
    dx    = dxhat * std_inv + dvar * 2.0 * (x - mean) / N + dmean / N
    dw    = (dy * xhat).sum(axis=tuple(range(dy.ndim - 1)))
    db    = dy.sum(axis=tuple(range(dy.ndim - 1)))
    return dx, dw, db


def attention_fwd(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    mask: np.ndarray = None
):
    """
    Scaled dot-product attention — causal masking applied via additive mask.
    Shapes: (..., heads, T, head_dim)
    Returns (out, cache)
    """
    d_k   = q.shape[-1]
    scale = 1.0 / np.sqrt(d_k)
    scores = q @ k.swapaxes(-2, -1) * scale   # (..., H, T, T)

    if mask is not None:
        scores = scores + mask                 # add -inf to future positions

    weights = softmax(scores)                  # (..., H, T, T)
    out     = weights @ v                      # (..., H, T, head_dim)
    return out, (q, k, v, weights, scale)


def attention_bwd(dout: np.ndarray, cache):
    """Backprop through scaled dot-product attention."""
    q, k, v, weights, scale = cache

    dv      = weights.swapaxes(-2, -1) @ dout            # (..., H, head_dim, T)  → T, head_dim
    dv      = weights.swapaxes(-2, -1) @ dout

    dw      = dout @ v.swapaxes(-2, -1)                  # (..., H, T, T)
    # Backprop through softmax: dscores = w ⊙ (dw - (dw ⊙ w).sum)
    dscores = weights * (dw - (dw * weights).sum(
        axis=-1, keepdims=True))
    dscores *= scale

    dq = dscores @ k
    dk = dscores.swapaxes(-2, -1) @ q
    return dq, dk, dv


# ─────────────────────────────────────────────────────────────────────────────
# GPT Model
# ─────────────────────────────────────────────────────────────────────────────

class GPT:
    """
    A complete GPT-style language model in raw NumPy.

    Config keys:
        vocab_size   – vocabulary size
        d_model      – embedding / hidden dimension
        n_heads      – number of attention heads
        n_layers     – number of transformer blocks
        max_seq_len  – maximum context length
    """

    DEFAULT_CONFIG = {
        "vocab_size": 8000,
        "d_model":    128,
        "n_heads":    4,
        "n_layers":   4,
        "max_seq_len": 256,
    }

    def __init__(self, config: dict = None):
        cfg = {**self.DEFAULT_CONFIG, **(config or {})}
        self.config = cfg

        V  = cfg["vocab_size"]
        C  = cfg["d_model"]
        H  = cfg["n_heads"]
        L  = cfg["n_layers"]
        T  = cfg["max_seq_len"]
        assert C % H == 0, "d_model must be divisible by n_heads"
        self.head_dim = C // H

        # ── Weight initialisation (scaled normal, GPT-2 style) ────────────
        s = 0.02
        self.p = {}

        # Embeddings
        self.p["wte"] = np.random.randn(V, C) * s   # token embed
        self.p["wpe"] = np.random.randn(T, C) * s   # positional embed

        for i in range(L):
            # Pre-LayerNorm 1 (before attention)
            self.p[f"ln1_w_{i}"] = np.ones(C)
            self.p[f"ln1_b_{i}"] = np.zeros(C)
            # QKV projection (combined for efficiency)
            self.p[f"qkv_w_{i}"] = np.random.randn(C, 3 * C) * s
            self.p[f"qkv_b_{i}"] = np.zeros(3 * C)
            # Attention output projection
            self.p[f"attn_w_{i}"] = np.random.randn(C, C) * s
            self.p[f"attn_b_{i}"] = np.zeros(C)
            # Pre-LayerNorm 2 (before MLP)
            self.p[f"ln2_w_{i}"] = np.ones(C)
            self.p[f"ln2_b_{i}"] = np.zeros(C)
            # MLP: expand 4× then project back
            self.p[f"fc_w_{i}"]   = np.random.randn(C, 4 * C) * s
            self.p[f"fc_b_{i}"]   = np.zeros(4 * C)
            self.p[f"proj_w_{i}"] = np.random.randn(4 * C, C) * s
            self.p[f"proj_b_{i}"] = np.zeros(C)

        # Final layer norm
        self.p["ln_f_w"] = np.ones(C)
        self.p["ln_f_b"] = np.zeros(C)

        # Causal mask — shape (T, T), upper-triangle = -1e9
        mask = np.full((T, T), -1e9)
        self.causal_mask = np.triu(mask, k=1)

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(self, token_ids: np.ndarray, return_cache: bool = False):
        """
        token_ids : (seq_len,) or (batch, seq_len) int array
        Returns   : logits (seq_len, vocab) — or (batch, seq_len, vocab)

        When return_cache=True also returns a list of per-layer caches
        needed for backprop.
        """
        p       = self.p
        C, H    = self.config["d_model"], self.config["n_heads"]
        L, hd   = self.config["n_layers"], self.head_dim
        batched = token_ids.ndim == 2
        ids     = token_ids if batched else token_ids[None]   # (B, T)
        B, T    = ids.shape

        # Embeddings
        x = p["wte"][ids] + p["wpe"][:T]       # (B, T, C)
        mask = self.causal_mask[:T, :T]          # (T, T)

        cache_list = []

        for i in range(L):
            # ── Attention block ───────────────────────────────────────────
            residual = x
            x_ln, ln1_cache = layer_norm_fwd(
                x, p[f"ln1_w_{i}"], p[f"ln1_b_{i}"]
            )
            # QKV linear
            qkv = x_ln @ p[f"qkv_w_{i}"] + p[f"qkv_b_{i}"]  # (B,T,3C)
            q, k, v = np.split(qkv, 3, axis=-1)               # each (B,T,C)

            # Reshape into heads: (B, H, T, head_dim)
            def to_heads(t):
                return t.reshape(B, T, H, hd).transpose(0, 2, 1, 3)

            q, k, v = to_heads(q), to_heads(k), to_heads(v)

            attn_out, attn_cache = attention_fwd(q, k, v, mask)

            # Merge heads back: (B, T, C)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, C)
            attn_proj = attn_out @ p[f"attn_w_{i}"] + p[f"attn_b_{i}"]
            x = residual + attn_proj

            # ── MLP block ─────────────────────────────────────────────────
            residual = x
            x_ln2, ln2_cache = layer_norm_fwd(
                x, p[f"ln2_w_{i}"], p[f"ln2_b_{i}"]
            )
            fc_pre  = x_ln2 @ p[f"fc_w_{i}"] + p[f"fc_b_{i}"]  # (B,T,4C)
            fc_act  = gelu(fc_pre)
            mlp_out = fc_act @ p[f"proj_w_{i}"] + p[f"proj_b_{i}"]
            x       = residual + mlp_out

            if return_cache:
                cache_list.append({
                    "ln1": ln1_cache,
                    "x_ln": x_ln,
                    "qkv_in": x_ln,
                    "q": q, "k": k, "v": v,
                    "attn": attn_cache,
                    "attn_out_merged": attn_out,
                    "residual_attn": residual,
                    "ln2": ln2_cache,
                    "x_ln2": x_ln2,
                    "fc_pre": fc_pre,
                    "fc_act": fc_act,
                    "residual_mlp": residual,
                })

        x_ln_f, ln_f_cache = layer_norm_fwd(x, p["ln_f_w"], p["ln_f_b"])
        logits = x_ln_f @ p["wte"].T      # weight-tied projection (B, T, V)

        if not batched:
            logits = logits[0]

        if return_cache:
            return logits, (x, x_ln_f, ln_f_cache, ids, cache_list)
        return logits

    # ── Loss ─────────────────────────────────────────────────────────────────

    def loss(self, token_ids: np.ndarray):
        """
        Cross-entropy loss over a sequence.
        token_ids: (B, T)
        Returns scalar loss, logits (B, T, V)
        """
        logits, cache = self.forward(token_ids, return_cache=True)

        # Targets are inputs shifted by 1
        targets = token_ids[:, 1:]                  # (B, T-1)
        pred    = logits[:, :-1, :]                 # (B, T-1, V)

        B, T1, V = pred.shape
        # Stable cross-entropy: log-softmax then index
        logp     = pred - pred.max(axis=-1, keepdims=True)
        logp     = logp - np.log(np.exp(logp).sum(axis=-1, keepdims=True))
        loss_val = -logp[np.arange(B)[:, None],
                         np.arange(T1)[None, :],
                         targets].mean()
        return float(loss_val), logits, cache

    # ── Backward pass ────────────────────────────────────────────────────────

    def backward(self, token_ids: np.ndarray, logits, cache):
        """
        Compute gradients for all parameters via manual backprop.
        Returns a gradient dict with the same keys as self.p.
        """
        p = self.p
        C, H = self.config["d_model"], self.config["n_heads"]
        L, hd = self.config["n_layers"], self.head_dim
        B, T  = token_ids.shape

        grads = {k: np.zeros_like(v) for k, v in p.items()}

        # ── Gradient of loss w.r.t. logits ───────────────────────────────
        targets = token_ids[:, 1:]          # (B, T-1)
        pred    = logits[:, :-1, :]         # (B, T-1, V)
        probs   = softmax(pred)             # (B, T-1, V)

        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None],
                np.arange(T - 1)[None, :],
                targets] -= 1.0
        dlogits /= (B * (T - 1))

        # Pad dlogits to (B, T, V) for the rest of backprop
        dlogits_full = np.zeros((B, T, self.config["vocab_size"]))
        dlogits_full[:, :-1, :] = dlogits

        # ── Backprop through final projection + final LayerNorm ──────────
        x_main, x_ln_f, ln_f_cache, ids, block_caches = cache

        # dL/d(x_ln_f) = dlogits @ wte  (weight-tied)
        dx_ln_f = dlogits_full @ p["wte"]             # (B, T, C)
        # dL/d(wte) from projection: dlogits.T @ x_ln_f  → shape (V, C)
        grads["wte"] += (
            dlogits_full.reshape(B * T, -1).T   # (V, B*T)
            @ x_ln_f.reshape(B * T, C)          # (B*T, C)
        )                                        # → (V, C)  ✓

        # Back through final LN
        dx, grads["ln_f_w"], grads["ln_f_b"] = layer_norm_bwd(
            dx_ln_f, ln_f_cache
        )

        # ── Backprop through transformer blocks (reverse order) ───────────
        for i in reversed(range(L)):
            bc = block_caches[i]

            # ── MLP residual ──────────────────────────────────────────────
            # dx passes straight through residual
            dresidual_mlp = dx.copy()
            dmlp = dx

            # proj_w back: mlp_out = fc_act @ proj_w + proj_b
            grads[f"proj_w_{i}"] += bc["fc_act"].reshape(B*T, 4*C).T @ dmlp.reshape(B*T, C)
            grads[f"proj_b_{i}"] += dmlp.reshape(B*T, C).sum(axis=0)
            dfc_act = dmlp @ p[f"proj_w_{i}"].T       # (B, T, 4C)

            # GELU back
            dfc_pre = dfc_act * gelu_grad(bc["fc_pre"])

            # fc_w back: fc_pre = x_ln2 @ fc_w + fc_b
            grads[f"fc_w_{i}"] += bc["x_ln2"].reshape(B*T, C).T @ dfc_pre.reshape(B*T, 4*C)
            grads[f"fc_b_{i}"] += dfc_pre.reshape(B*T, 4*C).sum(axis=0)
            dx_ln2 = dfc_pre @ p[f"fc_w_{i}"].T       # (B, T, C)

            # LN2 back
            dx_after_ln2, grads[f"ln2_w_{i}"], grads[f"ln2_b_{i}"] = (
                layer_norm_bwd(dx_ln2, bc["ln2"])
            )
            dx = dresidual_mlp + dx_after_ln2

            # ── Attention residual ────────────────────────────────────────
            dresidual_attn = dx.copy()
            dattn_proj = dx

            # Attention output projection back
            grads[f"attn_w_{i}"] += (
                bc["attn_out_merged"].reshape(B*T, C).T
                @ dattn_proj.reshape(B*T, C)
            )
            grads[f"attn_b_{i}"] += dattn_proj.reshape(B*T, C).sum(axis=0)
            dattn_merged = dattn_proj @ p[f"attn_w_{i}"].T    # (B, T, C)

            # Reshape to (B, H, T, head_dim) for attention backprop
            dattn_heads = dattn_merged.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            dq, dk, dv = attention_bwd(dattn_heads, bc["attn"])

            # Merge back to (B, T, C)
            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, C)
            dk = dk.transpose(0, 2, 1, 3).reshape(B, T, C)
            dv = dv.transpose(0, 2, 1, 3).reshape(B, T, C)
            dqkv = np.concatenate([dq, dk, dv], axis=-1)     # (B, T, 3C)

            # QKV projection back
            grads[f"qkv_w_{i}"] += (
                bc["x_ln"].reshape(B*T, C).T @ dqkv.reshape(B*T, 3*C)
            )
            grads[f"qkv_b_{i}"] += dqkv.reshape(B*T, 3*C).sum(axis=0)
            dx_ln1 = dqkv @ p[f"qkv_w_{i}"].T                # (B, T, C)

            # LN1 back
            dx_after_ln1, grads[f"ln1_w_{i}"], grads[f"ln1_b_{i}"] = (
                layer_norm_bwd(dx_ln1, bc["ln1"])
            )
            dx = dresidual_attn + dx_after_ln1

        # ── Backprop through embeddings ───────────────────────────────────
        # Positional embedding gradient
        grads["wpe"][:T] += dx.sum(axis=0)        # (T, C)

        # Token embedding gradient: accumulate at token positions
        np.add.at(grads["wte"], ids, dx)

        return grads

    # ── Text generation ───────────────────────────────────────────────────────

    def generate(
        self,
        prompt_ids: list,
        max_new_tokens: int = 150,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.92,
        eos_id: int = None,
    ) -> list:
        """
        Autoregressive generation using top-k + top-p (nucleus) sampling.
        Returns list of generated token ids (not including prompt).
        """
        T_max = self.config["max_seq_len"]
        ids   = list(prompt_ids)

        for _ in range(max_new_tokens):
            ctx     = np.array(ids[-T_max:], dtype=np.int32)
            logits  = self.forward(ctx)         # (T, V)
            logits  = logits[-1] / temperature  # last-token logits

            # ── Top-k filter ──────────────────────────────────────────────
            if top_k > 0:
                top_k   = min(top_k, logits.size)
                kth_val = np.sort(logits)[-top_k]
                logits  = np.where(logits < kth_val, -1e9, logits)

            # ── Top-p (nucleus) filter ────────────────────────────────────
            if top_p < 1.0:
                sorted_idx  = np.argsort(logits)[::-1]
                sorted_probs = softmax(logits[sorted_idx])
                cumsum       = np.cumsum(sorted_probs)
                # Remove tokens beyond cumulative top_p threshold
                cutoff_mask  = cumsum > top_p
                cutoff_mask[0] = False          # always keep the top token
                logits[sorted_idx[cutoff_mask]] = -1e9

            probs      = softmax(logits)
            next_token = int(np.random.choice(len(probs), p=probs))
            ids.append(next_token)

            if eos_id is not None and next_token == eos_id:
                break

        return ids[len(prompt_ids):]

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save weights + config to a .npz file."""
        data = {k: v for k, v in self.p.items()}
        data["__config__"] = np.array(
            [json.dumps(self.config)], dtype=object
        )
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> "GPT":
        """Load from a .npz file."""
        data  = np.load(path + ".npz", allow_pickle=True)
        cfg   = json.loads(str(data["__config__"][0]))
        model = cls(cfg)
        for key in list(model.p.keys()):
            if key in data:
                model.p[key] = data[key]
        return model

    def parameter_count(self) -> int:
        return sum(v.size for v in self.p.values())
