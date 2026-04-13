"""
Word-level tokenizer built from scratch — no ML frameworks.
Builds a vocabulary from the training corpus and handles
encode / decode with special tokens.
"""

import re
import json
from collections import Counter
from pathlib import Path


# ── Special tokens ────────────────────────────────────────────────────────────
PAD   = "<PAD>"
UNK   = "<UNK>"
BOS   = "<BOS>"
EOS   = "<EOS>"
SEP   = "<SEP>"    # separates retrieved context from query
SPECIAL = [PAD, UNK, BOS, EOS, SEP]


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokenize(text: str) -> list:
    """
    Split text into word-level tokens, keeping punctuation as separate tokens.
    e.g. "price-to-earnings" → ["price", "-", "to", "-", "earnings"]
    """
    text = _normalize(text)
    # Split on whitespace and punctuation, keeping punctuation tokens
    return re.findall(r"\b\w+\b|[^\w\s]", text)


class Tokenizer:
    def __init__(self):
        self.token2id: dict = {}
        self.id2token: dict = {}
        self._built = False

    # ── Build vocabulary ──────────────────────────────────────────────────────

    def build(self, texts: list, max_vocab: int = 8000, min_freq: int = 1):
        """Build vocab from a list of text strings."""
        counts = Counter()
        for text in texts:
            counts.update(_tokenize(text))

        # Keep the most frequent tokens
        most_common = [tok for tok, cnt in counts.most_common(max_vocab)
                       if cnt >= min_freq]

        vocab = SPECIAL + most_common
        vocab = vocab[:max_vocab]

        self.token2id = {t: i for i, t in enumerate(vocab)}
        self.id2token = {i: t for t, i in self.token2id.items()}
        self._built = True

    # ── Encode / Decode ───────────────────────────────────────────────────────

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> list:
        tokens = _tokenize(text)
        ids = [self.token2id.get(t, self.token2id[UNK]) for t in tokens]
        if add_bos:
            ids = [self.token2id[BOS]] + ids
        if add_eos:
            ids = ids + [self.token2id[EOS]]
        return ids

    def decode(self, ids: list, skip_special: bool = True) -> str:
        tokens = []
        for i in ids:
            tok = self.id2token.get(i, UNK)
            if skip_special and tok in SPECIAL:
                continue
            tokens.append(tok)
        # Re-join: add spaces between words but not before punctuation
        result = ""
        for tok in tokens:
            if result and not re.match(r"[^\w]", tok):
                result += " "
            result += tok
        return result.strip()

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self.token2id)

    @property
    def pad_id(self) -> int:
        return self.token2id[PAD]

    @property
    def bos_id(self) -> int:
        return self.token2id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token2id[EOS]

    @property
    def unk_id(self) -> int:
        return self.token2id[UNK]

    @property
    def sep_id(self) -> int:
        return self.token2id[SEP]

    # ── Persist ───────────────────────────────────────────────────────────────

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"token2id": self.token2id}, f)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.token2id = data["token2id"]
        tok.id2token = {int(i): t for t, i in tok.token2id.items()}
        tok._built = True
        return tok
