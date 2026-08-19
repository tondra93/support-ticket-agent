"""
Local vector knowledge base using TF-IDF + cosine similarity.

This replaces the flat mock KB lookup with a real retrieval step: articles
within a category are ranked by similarity to the ticket text. It requires
no external API keys and runs entirely locally via scikit-learn.
"""

import logging
from typing import List, Dict, Optional

logger = logging.getLogger("ticket_agent.vector_kb")

# --- Knowledge base corpus -----------------------------------------------

_KB = {
    "billing": [
        {"id": "KB-101", "title": "How billing cycles work", "text": "Charges post on the 1st of each billing cycle. Refund requests within 14 days are auto-approved."},
        {"id": "KB-102", "title": "Updating payment method", "text": "Customers can update card details from Account > Billing > Payment Methods."},
    ],
    "technical": [
        {"id": "KB-201", "title": "App crash on login", "text": "Known issue on app v3.2, fixed in v3.3. Recommend user updates the app."},
        {"id": "KB-202", "title": "Sync errors", "text": "Sync failures are usually resolved by logging out and back in."},
    ],
    "account": [
        {"id": "KB-301", "title": "Password reset", "text": "Send the customer the self-service password reset link."},
        {"id": "KB-302", "title": "Account deletion", "text": "Account deletion requests must be confirmed via the registered email before processing."},
    ],
    "refund": [
        {"id": "KB-101", "title": "How billing cycles work", "text": "Charges post on the 1st of each billing cycle. Refund requests within 14 days are auto-approved."},
        {"id": "KB-401", "title": "Refund policy", "text": "Refunds outside the 14-day window require manager approval."},
    ],
    "feature_request": [],
    "spam": [],
    "other": [],
}


def _article_text(article: Dict) -> str:
    return f"{article['title']} {article['text']}"


class VectorKB:
    """Simple category-scoped TF-IDF retriever."""

    def __init__(self, corpus: Optional[Dict[str, List[Dict]]] = None):
        self.corpus = corpus or _KB
        self._vectorizers: Dict[str, any] = {}
        self._matrices: Dict[str, any] = {}
        self._indexed = False

    def _ensure_indexed(self):
        if self._indexed:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:  # pragma: no cover - scikit-learn is a required dep
            logger.warning("scikit-learn not available; vector KB search disabled")
            return

        for category, articles in self.corpus.items():
            if not articles:
                continue
            texts = [_article_text(a) for a in articles]
            vectorizer = TfidfVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform(texts)
            self._vectorizers[category] = vectorizer
            self._matrices[category] = matrix
        self._indexed = True

    def get_articles(self, category: str) -> List[Dict]:
        """Return all articles in a category (legacy flat lookup)."""
        return list(self.corpus.get(category, []))

    def search(self, query: str, category: str, top_k: int = 2) -> List[Dict]:
        """
        Return the top-k articles for a category ranked by TF-IDF similarity
        to the query. Falls back to the first top_k flat articles if indexing
        fails or the category has no vectorizer.
        """
        self._ensure_indexed()

        articles = self.corpus.get(category, [])
        if not articles:
            return []

        if category not in self._vectorizers:
            return articles[:top_k]

        try:
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError:  # pragma: no cover
            return articles[:top_k]

        vectorizer = self._vectorizers[category]
        matrix = self._matrices[category]
        query_vec = vectorizer.transform([query.lower()])
        scores = cosine_similarity(query_vec, matrix).flatten()

        ranked = sorted(
            zip(articles, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        logger.info(
            f"tool=vector_kb_search category={category} query={query!r} "
            f"results={len(ranked[:top_k])}"
        )
        return [article for article, _ in ranked[:top_k]]


# --- Module-level singleton ----------------------------------------------

_kb = VectorKB()


def search(query: str, category: str, top_k: int = 2) -> List[Dict]:
    return _kb.search(query, category, top_k)


def get_articles(category: str) -> List[Dict]:
    return _kb.get_articles(category)
