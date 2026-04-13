"""
DiamondHands Scratch LLM — Chatbot core.
Combines:
  1. GPT transformer (from scratch, NumPy only)
  2. TF-IDF knowledge-base retrieval from the financial corpus
  3. Live DuckDuckGo web search when the user asks to search
  4. Sentence-level answer assembly — retrieval-first, model as fallback
"""

import re
import math
from pathlib import Path

from model import GPT
from tokenizer import Tokenizer
from retrieval import KnowledgeBase
from search import search_and_summarize


WEIGHTS_PATH = Path(__file__).parent / "weights" / "model"
TOKENIZER_PATH = Path(__file__).parent / "weights" / "tokenizer.json"
CORPUS_PATH = Path(__file__).parent / "data" / "corpus.txt"

# Trigger phrases for live web search
_SEARCH_TRIGGERS = re.compile(
    r"\b(search|look up|find|what is the (current|latest|today'?s?)|"
    r"news|price of|rate of|recent|right now|today)\b",
    re.IGNORECASE,
)


def _tokenize_simple(text: str) -> list:
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


class FinanceBot:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.kb = KnowledgeBase(str(CORPUS_PATH))
        self.model = None
        self.tokenizer = None
        self._ready = False
        self._history = []

    # ── Initialisation ───────────────────────────────────────────────────────

    def load_or_train(self, steps: int = 300, progress_callback=None) -> str:
        """Load pre-trained weights if available, else train from scratch."""
        from trainer import Trainer

        if (
            WEIGHTS_PATH.with_suffix(".npz").exists()
            and TOKENIZER_PATH.exists()
        ):
            if self.verbose:
                print("Loading existing weights...")
            self.model = GPT.load(str(WEIGHTS_PATH))
            self.tokenizer = Tokenizer.load(str(TOKENIZER_PATH))
            self._ready = True
            n_params = self.model.parameter_count()
            return (
                f"Loaded model ({n_params:,} parameters, "
                f"vocab={self.model.config['vocab_size']})"
            )

        if self.verbose:
            print("No saved weights found — training from scratch...")

        corpus = Path(CORPUS_PATH).read_text(encoding="utf-8")
        self.tokenizer = Tokenizer()
        self.tokenizer.build([corpus], max_vocab=6000)

        # Balanced model — fast enough to train on CPU, better than original
        cfg = {
            "vocab_size": self.tokenizer.vocab_size,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "max_seq_len": 256,
        }
        self.model = GPT(cfg)
        n_params = self.model.parameter_count()
        if self.verbose:
            print(
                f"Model: {n_params:,} parameters  "
                f"(vocab={cfg['vocab_size']}, "
                f"d_model={cfg['d_model']}, "
                f"layers={cfg['n_layers']})"
            )

        trainer = Trainer(
            self.model,
            corpus_path=str(CORPUS_PATH),
            weights_dir=str(WEIGHTS_PATH.parent),
            lr=3e-4,
            batch_size=16,
            seq_len=128,
        )
        trainer.prepare(self.tokenizer)
        trainer.train(
            steps=steps,
            log_every=50,
            save_every=steps,
            progress_callback=progress_callback,
        )

        self.tokenizer.save(str(TOKENIZER_PATH))
        self._ready = True
        return f"Training complete. Model saved ({n_params:,} parameters)."

    # ── Inference ────────────────────────────────────────────────────────────

    def reply(self, user_text: str) -> str:
        """
        Generate a response. Strategy (Option A — retrieval-first):
          1. Web-search if the query asks for current data.
          2. Retrieve top passages from the knowledge base.
          3. Assemble answer from the best matching sentences.
          4. Fall back to GPT generation only when retrieval is thin.
        """
        assert self._ready, "Call load_or_train() first."

        # Step 1: web search if needed
        web_context = ""
        if _SEARCH_TRIGGERS.search(user_text):
            web_context = search_and_summarize(user_text, max_results=5)
            if web_context and "[No search" not in web_context:
                self.kb.add_text(web_context)

        # Step 2: retrieve relevant passages
        kb_context = self.kb.retrieve(user_text, top_k=4)

        # Step 3: assemble answer from retrieved text
        answer = self._assemble_answer(user_text, kb_context, web_context)

        # Step 4: GPT fallback if retrieval returned too little
        if len(answer.split()) < 25:
            gen = self._generate_snippet(user_text, kb_context, web_context)
            if len(gen.split()) > len(answer.split()):
                answer = gen

        self._history.append(("user", user_text))
        self._history.append(("bot", answer))
        if len(self._history) > 20:
            self._history = self._history[-20:]

        return answer

    def _assemble_answer(
        self, question: str, kb_text: str, web_text: str
    ) -> str:
        """
        Build a coherent answer by selecting the most relevant sentences
        from retrieved corpus passages and live web snippets.
        """
        parts = []

        if kb_text:
            best = _select_sentences(question, kb_text, max_words=150)
            if best:
                parts.append(best)

        if web_text and "[No search" not in web_text:
            snippets = re.findall(r"\n    (.+)", web_text)
            if snippets:
                live = " | ".join(
                    s for s in snippets[:3] if len(s) > 10
                )
                if live:
                    parts.append(f"**Live web data:** {live}")

        return "\n\n".join(parts)

    def _generate_snippet(
        self, question: str, kb_context: str, web_context: str
    ) -> str:
        """Use the GPT model as fallback when retrieval is insufficient."""
        ctx_parts = [
            p for p in [kb_context, web_context]
            if p and "[No search" not in p
        ]
        context = " ".join(ctx_parts)
        prompt = self._build_prompt(question, context)

        ids = self.tokenizer.encode(prompt, add_bos=True)
        gen = self.model.generate(
            ids,
            max_new_tokens=200,
            temperature=0.72,
            top_k=40,
            top_p=0.90,
            eos_id=self.tokenizer.eos_id,
        )
        raw = self.tokenizer.decode(gen, skip_special=True).strip()
        return _dedup_ngrams(raw, n=4)

    def _build_prompt(self, question: str, context: str) -> str:
        parts = []
        if context:
            parts.append(" ".join(context.split()[:300]))
        parts.append(f"Question: {question.strip()} Answer:")
        return " ".join(parts)

    def reset(self):
        self._history = []


# ── Sentence-level relevance selection ──────────────────────────────────────

def _select_sentences(
    question: str, text: str, max_words: int = 150
) -> str:
    """
    Score each sentence in `text` by term-overlap with `question`.
    Return the highest-scoring sentences (up to max_words) sorted by
    their original position so the output reads naturally.
    """
    q_terms = set(_tokenize_simple(question))

    raw_sents = re.split(r"(?<=[.!?])\s+", text)
    sentences = [
        (i, s.strip())
        for i, s in enumerate(raw_sents)
        if len(s.split()) >= 5
    ]

    if not sentences:
        return text[:600]

    scored = []
    seen_sents: set = set()
    for idx, sent in sentences:
        # Deduplicate identical sentences across overlapping passages
        key = sent.lower()
        if key in seen_sents:
            continue
        seen_sents.add(key)
        s_tokens = set(_tokenize_simple(sent))
        overlap = len(q_terms & s_tokens)
        score = overlap / math.sqrt(max(len(s_tokens), 1))
        scored.append((score, idx, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    chosen = []
    word_count = 0
    for score, idx, sent in scored:
        if score == 0:
            break
        chosen.append((idx, sent))
        word_count += len(sent.split())
        if word_count >= max_words:
            break

    chosen.sort(key=lambda x: x[0])
    return " ".join(s for _, s in chosen)


def _dedup_ngrams(text: str, n: int = 5) -> str:
    """Remove repeated n-gram sequences (common in small LMs)."""
    words = text.split()
    if len(words) < 2 * n:
        return text
    seen = set()
    result = []
    i = 0
    while i < len(words):
        gram = tuple(words[i: i + n])
        if gram in seen and len(gram) == n:
            i += n
        else:
            if len(gram) == n:
                seen.add(gram)
            result.append(words[i])
            i += 1
    return " ".join(result)
