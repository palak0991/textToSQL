"""Retrieval for the Text-to-SQL prompt (the "R" in RAG).

Two kinds of knowledge are retrieved per question and injected into the prompt:
  * glossary  - business definitions ("revenue excludes cancelled orders"),
  * examples  - similar solved question -> SQL pairs (few-shot learning).

Backends (EMBEDDING_PROVIDER):
  local        TF-IDF over unigrams+bigrams, pure numpy. No API key, no network, instant.
  google_genai / openai   dense embeddings via LangChain, cached on disk.
If a dense backend fails (missing key, network, rate limit) the retriever silently falls back
to the local backend so the app keeps answering; `fallback_reason` records why.
The knowledge base is tiny (dozens of items), so a numpy cosine search is exact and fast;
swap `Index` for pgvector/Chroma/FAISS if it grows to thousands of items.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
DEFAULT_EMBEDDING_MODELS = {
    "google_genai": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
}

STOPWORDS = set("""a an the of in on for to and or is are was were be been by with at from as it its this that
these those what which who whom how many much do does did me my our us we show list give tell get find
please can could would should all any each every i you your there their than then""".split())


# ------------------------------------------------------------------ data
@dataclass
class Item:
    id: str
    kind: str      # "example" | "glossary"
    text: str      # the text that gets embedded
    payload: dict  # what we hand back to the prompt


@dataclass
class Hit:
    item: Item
    score: float


def _read_json(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_glossary(knowledge_dir: Path | str = KNOWLEDGE_DIR) -> list[dict]:
    return _read_json(Path(knowledge_dir) / "glossary.json")


def load_items(knowledge_dir: Path | str = KNOWLEDGE_DIR, include_user_examples: bool = True) -> list[Item]:
    d = Path(knowledge_dir)
    items = []
    for g in load_glossary(d):
        text = " ".join([g["term"], *g.get("aliases", []), g["definition"]])
        items.append(Item(f"g:{g['term']}", "glossary", text, g))
    for i, e in enumerate(_read_json(d / "examples.json")):
        items.append(Item(f"e:{i}", "example", e["question"], {**e, "source": "seed"}))
    if include_user_examples:
        for i, e in enumerate(_read_json(d / "user_examples.json")):
            items.append(Item(f"u:{i}", "example", e["question"], {**e, "source": "user"}))
    return items


# ------------------------------------------------------------------ embedders
def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokens(text: str) -> list[str]:
    words = [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class TfidfEmbedder:
    """Dependency-free sparse retriever (as dense numpy vectors). Must be fit on the corpus."""
    name = "local-tfidf"

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        docs = [Counter(_tokens(t)) for t in texts]
        df = Counter(tok for d in docs for tok in d)
        vocab = sorted(df)
        self.vocab = {tok: i for i, tok in enumerate(vocab)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in vocab])
        return self

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)))
        for r, t in enumerate(texts):
            for tok, c in Counter(_tokens(t)).items():
                j = self.vocab.get(tok)
                if j is not None:
                    mat[r, j] = (1 + math.log(c)) * self.idf[j]
        return _normalize(mat)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class ApiEmbedder:
    """Dense embeddings from a provider, through LangChain."""

    def __init__(self, provider: str, model: str):
        self.name = f"{provider}:{model}"
        if provider == "google_genai":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            self._emb = GoogleGenerativeAIEmbeddings(model=model)
        elif provider == "openai":
            from langchain_openai import OpenAIEmbeddings
            self._emb = OpenAIEmbeddings(model=model)
        else:
            raise ValueError(f"No embedding backend for provider '{provider}' "
                             "(Anthropic has no embeddings API; use local, google_genai or openai).")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(self._emb.embed_documents(texts), dtype=float))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array([self._emb.embed_query(text)], dtype=float))[0]


def make_embedder(settings):
    provider = (settings.embedding_provider or "local").lower()
    if provider == "local":
        return TfidfEmbedder(), ""
    model = settings.embedding_model or DEFAULT_EMBEDDING_MODELS.get(provider, "")
    try:
        return ApiEmbedder(provider, model), ""
    except Exception as e:  # missing package / key / unknown provider
        return TfidfEmbedder(), f"{type(e).__name__}: {e}"[:200]


# ------------------------------------------------------------------ index + retriever
class Index:
    def __init__(self, items: list[Item], embedder, cache_dir: Path | None = None):
        self.items, self.embedder = items, embedder
        texts = [i.text for i in items]
        if isinstance(embedder, TfidfEmbedder):
            embedder.fit(texts)
            self.matrix = embedder.embed_documents(texts)
        else:
            self.matrix = self._cached(texts, cache_dir)

    def _cached(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        path = None
        if cache_dir:
            key = hashlib.sha256("\n".join([self.embedder.name, *texts]).encode()).hexdigest()[:16]
            path = Path(cache_dir) / f"emb-{key}.npy"
            if path.exists():
                return np.load(path)
        mat = self.embedder.embed_documents(texts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, mat)
        return mat

    def search_many(self, query: str, spec: dict[str, int], min_score: float = 0.0) -> dict[str, list[Hit]]:
        out = {kind: [] for kind in spec}
        if not self.items:
            return out
        scores = self.matrix @ self.embedder.embed_query(query)  # cosine: all vectors are unit length
        for idx in np.argsort(-scores):
            s = float(scores[idx])
            if s <= min_score:
                break
            item = self.items[idx]
            if item.kind in out and len(out[item.kind]) < spec[item.kind]:
                out[item.kind].append(Hit(item, s))
            if all(len(out[k]) >= spec[k] for k in spec):
                break
        return out


class Retriever:
    def __init__(self, embedder, knowledge_dir: Path | str = KNOWLEDGE_DIR, include_user_examples: bool = True):
        self.dir = Path(knowledge_dir)
        self.include_user_examples = include_user_examples
        self._embedder = embedder
        self.fallback_reason = ""
        self.last_backend = ""
        self._build()

    def _build(self) -> None:
        self.items = load_items(self.dir, self.include_user_examples)
        self._local = None
        try:
            self.primary = Index(self.items, self._embedder, self.dir / ".cache")
        except Exception as e:  # e.g. no network while embedding the corpus
            self.fallback_reason = f"{type(e).__name__}: {e}"[:200]
            self.primary = self._local_index()
        self.backend = self.primary.embedder.name

    def _local_index(self) -> Index:
        if self._local is None:
            self._local = Index(self.items, TfidfEmbedder())
        return self._local

    def retrieve(self, question: str, k_examples: int = 3, k_glossary: int = 2,
                 min_score: float = 0.0) -> dict:
        spec = {"example": k_examples, "glossary": k_glossary}
        try:
            found = self.primary.search_many(question, spec, min_score)
            self.last_backend = self.primary.embedder.name
        except Exception as e:  # query-time failure -> local fallback for this call
            self.fallback_reason = f"{type(e).__name__}: {e}"[:200]
            found = self._local_index().search_many(question, spec, min_score)
            self.last_backend = "local-tfidf (fallback)"
        return {
            "backend": self.last_backend,
            "examples": [{"question": h.item.payload["question"], "sql": h.item.payload["sql"],
                          "score": round(h.score, 3), "source": h.item.payload.get("source", "seed")}
                         for h in found["example"]],
            "glossary": [{"term": h.item.payload["term"], "definition": h.item.payload["definition"],
                          "score": round(h.score, 3)} for h in found["glossary"]],
        }

    def add_example(self, question: str, sql: str) -> None:
        """Persist a user-approved question -> SQL pair and re-index (the feedback loop)."""
        q, s = " ".join(question.split()), sql.strip().rstrip(";")
        if not q or not s:
            raise ValueError("Both question and sql are required.")
        path = self.dir / "user_examples.json"
        data = [d for d in _read_json(path) if " ".join(d["question"].lower().split()) != q.lower()]
        data.append({"question": q, "sql": s})
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._build()


def build_retriever(settings, include_user_examples: bool = True,
                    knowledge_dir: Path | str = KNOWLEDGE_DIR) -> Retriever:
    embedder, reason = make_embedder(settings)
    r = Retriever(embedder, knowledge_dir, include_user_examples)
    if reason and not r.fallback_reason:
        r.fallback_reason = reason
    return r
