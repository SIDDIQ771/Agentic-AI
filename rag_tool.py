from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_BASE = [
    {"id": "doc.refund_policy", "title": "Refund Policy",
     "text": "Refunds can be issued within 180 days of the original payment. "
             "Partial refunds are supported. Refunds are returned to the "
             "original payment method and typically settle within 3-5 "
             "business days."},
    {"id": "doc.dispute_process", "title": "How Disputes Work",
     "text": "A dispute can be opened by either party within 90 days of a "
             "transaction. Once opened, the counterparty has 10 days to "
             "respond with evidence before the dispute is auto-escalated "
             "to a claims specialist."},
    {"id": "doc.fees", "title": "Fee Structure",
     "text": "Standard transactions incur a 2.9% + $0.30 processing fee. "
             "International payments carry an additional 1.5% currency "
             "conversion fee."},
    {"id": "doc.invoicing_guide", "title": "Invoicing Guide",
     "text": "Invoices can be created as drafts and edited before sending. "
             "Recurring invoices support weekly, monthly, or custom "
             "schedules. Overdue invoices automatically trigger a reminder "
             "email after 3 days."},
    {"id": "doc.api_rate_limits", "title": "API Rate Limits",
     "text": "The platform API allows 100 requests per minute per account "
             "by default. Enterprise accounts can request higher limits "
             "through support."},
]

_vectorizer = TfidfVectorizer(stop_words="english")
_matrix = _vectorizer.fit_transform([d["text"] + " " + d["title"] for d in KNOWLEDGE_BASE])


def search_knowledge_base(query: str, top_n: int = 2) -> dict:
    qvec = _vectorizer.transform([query])
    sims = cosine_similarity(qvec, _matrix)[0]
    ranked = sorted(zip(KNOWLEDGE_BASE, sims), key=lambda x: -x[1])[:top_n]
    retrieved = [d for d, score in ranked if score > 0]

    if not retrieved:
        return {"answer": "No relevant documentation found.", "sources": []}

    top_doc = retrieved[0]
    return {
        "answer": f"[{top_doc['title']}] {top_doc['text']}",
        "sources": [d["id"] for d in retrieved],
    }
