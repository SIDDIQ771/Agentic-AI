import logging
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tool_registry import Tool, get_all_tools

logger = logging.getLogger("retriever")

_SHARED_RETRIEVER = None


def get_shared_retriever():
    global _SHARED_RETRIEVER
    if _SHARED_RETRIEVER is None:
        _SHARED_RETRIEVER = ToolRetriever()
    return _SHARED_RETRIEVER


def _try_load_embedding_backend():
    """Attempt to load a real embedding model. Returns None if unavailable
    (no package, no network to fetch weights, etc.) so callers can fall
    back cleanly instead of crashing."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding backend: sentence-transformers (all-MiniLM-L6-v2)")
        return model
    except Exception as e:
        logger.info(f"Embedding backend: falling back to TF-IDF ({type(e).__name__}: {e})")
        return None


class ToolRetriever:
    def __init__(self, tools: Optional[List[Tool]] = None, force_tfidf: bool = False):
        self.tools = tools or get_all_tools()
        self._embed_model = None if force_tfidf else _try_load_embedding_backend()

        corpus = [self._tool_text(t) for t in self.tools]

        if self._embed_model is not None:
            self._tool_vectors = self._embed_model.encode(corpus, normalize_embeddings=True)
        else:
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._tool_vectors = self.vectorizer.fit_transform(corpus)

        self.domains = sorted(set(t.domain for t in self.tools))
        domain_corpus = [
            " ".join(self._tool_text(t) for t in self.tools if t.domain == d)
            for d in self.domains
        ]
        if self._embed_model is not None:
            self._domain_vectors = self._embed_model.encode(domain_corpus, normalize_embeddings=True)
        else:
            self.domain_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._domain_vectors = self.domain_vectorizer.fit_transform(domain_corpus)

    @staticmethod
    def _tool_text(t: Tool) -> str:
        param_names = " ".join(p.name for p in t.params)
        return f"{t.name} {t.description} domain:{t.domain} params:{param_names}"

    def _embed_query(self, query: str, for_domain: bool = False):
        if self._embed_model is not None:
            return self._embed_model.encode([query], normalize_embeddings=True)
        vec = self.domain_vectorizer if for_domain else self.vectorizer
        return vec.transform([query])

    def classify_domain(self, query: str, top_n: int = 2) -> List[Tuple[str, float]]:
        qvec = self._embed_query(query, for_domain=True)
        sims = cosine_similarity(qvec, self._domain_vectors)[0]
        ranked = sorted(zip(self.domains, sims), key=lambda x: -x[1])
        return [(d, float(s)) for d, s in ranked[:top_n]]

    def retrieve(self, query: str, k: int = 5, domains: Optional[List[str]] = None
                 ) -> List[Tuple[Tool, float]]:
        idxs = list(range(len(self.tools)))
        if domains:
            idxs = [i for i, t in enumerate(self.tools) if t.domain in domains]

        qvec = self._embed_query(query, for_domain=False)
        sims = cosine_similarity(qvec, self._tool_vectors)[0]
        scored = sorted(((i, sims[i]) for i in idxs), key=lambda x: -x[1])
        return [(self.tools[i], float(score)) for i, score in scored[:k]]

    @property
    def backend_name(self) -> str:
        return "sentence-transformers" if self._embed_model is not None else "tfidf"
