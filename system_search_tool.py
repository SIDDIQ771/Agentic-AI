
def search_system_capabilities(query: str, retriever, top_n: int = 5) -> dict:
    results = retriever.retrieve(query, k=top_n)
    return {
        "matches": [
            {"tool": t.name, "domain": t.domain, "description": t.description}
            for t, score in results
        ]
    }


def check_request_status(session: dict) -> dict:
    last = session.get("last_execution")
    if not last:
        return {"status": "No previous request found in this session."}
    return {"status": last}
