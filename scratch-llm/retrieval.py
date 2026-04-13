"""
TF-IDF knowledge-base retrieval — built from scratch, no ML frameworks.
Indexes the financial corpus and retrieves relevant passages at query time.
"""

import re
import math
from collections import Counter, defaultdict
from pathlib import Path


def _tokenize(text: str) -> list:
    text = text.lower()
    return re.findall(r"\b[a-z0-9]+(?:'[a-z]+)?\b", text)


class TFIDF:
    """
    Term Frequency – Inverse Document Frequency retrieval engine.
    Documents are scored by TF-IDF cosine similarity to the query.
    """

    def __init__(self):
        self.docs:    list  = []    # raw text of each document
        self.tf:      list  = []    # list of {term: tf} per doc
        self.idf:     dict  = {}    # {term: idf_score}
        self.df:      dict  = defaultdict(int)  # {term: doc_freq}

    def index(self, documents: list):
        """Index a list of text strings."""
        self.docs = documents
        self.tf   = []
        self.df   = defaultdict(int)

        for doc in documents:
            tokens = _tokenize(doc)
            counts = Counter(tokens)
            n      = max(len(tokens), 1)
            tf_map = {t: c / n for t, c in counts.items()}
            self.tf.append(tf_map)
            for term in set(tokens):
                self.df[term] += 1

        N = len(documents)
        self.idf = {
            term: math.log((N + 1) / (df + 1)) + 1.0
            for term, df in self.df.items()
        }

    def query(self, text: str, top_k: int = 3) -> list:
        """
        Return the top_k most relevant document indices and their scores.
        """
        q_tokens = _tokenize(text)
        if not q_tokens or not self.docs:
            return []

        q_counts = Counter(q_tokens)
        q_n      = max(len(q_tokens), 1)
        q_tfidf  = {
            t: (c / q_n) * self.idf.get(t, 0.0)
            for t, c in q_counts.items()
        }

        scores = []
        for i, tf_map in enumerate(self.tf):
            doc_tfidf = {t: v * self.idf.get(t, 0.0)
                         for t, v in tf_map.items()}
            # Cosine similarity
            dot  = sum(q_tfidf.get(t, 0.0) * doc_tfidf.get(t, 0.0)
                       for t in q_tfidf)
            q_norm = math.sqrt(sum(v ** 2 for v in q_tfidf.values()))
            d_norm = math.sqrt(sum(v ** 2 for v in doc_tfidf.values()))
            score  = dot / (q_norm * d_norm + 1e-9)
            scores.append((score, i))

        scores.sort(reverse=True)
        return [(i, s) for s, i in scores[:top_k] if s > 0.0]


class KnowledgeBase:
    """
    Loads the financial corpus, splits it into passages,
    and answers queries via TF-IDF retrieval.
    """

    def __init__(self, corpus_path: str, passage_size: int = 3):
        self._tfidf    = TFIDF()
        self._passages = []
        self._load(corpus_path, passage_size)

    def _load(self, path: str, passage_size: int):
        text       = Path(path).read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        # Group paragraphs into windows of `passage_size` for richer context
        passages = []
        for i in range(0, len(paragraphs), max(1, passage_size - 1)):
            chunk = " ".join(paragraphs[i: i + passage_size])
            if chunk:
                passages.append(chunk)

        self._passages = passages
        self._tfidf.index(passages)

    def retrieve(self, query: str, top_k: int = 2) -> str:
        """
        Retrieve the most relevant passages for a query.
        Returns a formatted string ready for injection as context.
        """
        results = self._tfidf.query(query, top_k=top_k)
        if not results:
            return ""
        parts = []
        for idx, score in results:
            if score > 0.05:
                parts.append(self._passages[idx])
        return " ".join(parts)

    def add_text(self, text: str):
        """Dynamically add new text (e.g. from web search) to the index."""
        paragraphs = [p.strip() for p in text.split(". ") if len(p.strip()) > 40]
        self._passages.extend(paragraphs)
        self._tfidf.index(self._passages)
