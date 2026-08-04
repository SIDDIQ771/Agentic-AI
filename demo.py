import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from graph import build_graph, run_query, resume_confirmation
from retriever import get_shared_retriever
from selector import llm_available

QUERIES = [
    ("s1", "Send an invoice for $50 to john@example.com"),
    ("s2", "What was my total sales volume last month?"),
    ("s3", "Is there a dispute open from user_123?"),
    ("s4", "What tools are available for managing invoices?"),
    ("s5", "What's your refund policy?"),
    ("s6", "What's the status of my last request?"),
]


def print_trace(final_state):
    for line in final_state.get("trace", []):
        print("  " + line)


def main():
    retriever = get_shared_retriever()
    print(f"Tool registry: {len(retriever.tools)} tools across "
          f"{len(retriever.domains)} domains: {retriever.domains}")
    print(f"Retrieval backend: {retriever.backend_name}")
    print(f"LLM selector active: {llm_available()} "
          f"({'ANTHROPIC_API_KEY found' if llm_available() else 'no key set -> heuristic fallback'})")
    print("=" * 90)

    graph = build_graph()

    for session_id, q in QUERIES:
        print(f"\nUSER [{session_id}]: {q}")
        result = graph.invoke(
            {"session_id": session_id, "original_query": q, "steps": [],
             "step_index": 0, "step_results": []},
            config={"configurable": {"thread_id": session_id}},
        )

        if "__interrupt__" in result:
            interrupt_payload = result["__interrupt__"][0].value
            print(f"  [PAUSED] real interrupt fired: {interrupt_payload['message']}")
            # In a real UI this would wait for a human click. Auto-approving here.
            decision = "yes"
            print(f"  [RESUME] auto-answering '{decision}' for this offline demo")
            result = resume_confirmation(decision, session_id, graph)

        print_trace(result)
        print(f"  => step_results: {result.get('step_results')}")
        print("-" * 90)

 
    # Multi-step composite request
    
    print("\n" + "=" * 90)
    print("MULTI-STEP DEMO")
    composite_query = "Check if there's an open dispute for user_123 and then get their total sales volume last month"
    print(f"\nUSER [multi]: {composite_query}")
    result = graph.invoke(
        {"session_id": "multi", "original_query": composite_query,
         "steps": [], "step_index": 0, "step_results": []},
        config={"configurable": {"thread_id": "multi"}},
    )
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"  [PAUSED] {payload['message']}")
        result = resume_confirmation("yes", "multi", graph)
    print_trace(result)
    print(f"  => step_results ({len(result['step_results'])} steps):")
    for sr in result["step_results"]:
        print(f"     - {sr}")


if __name__ == "__main__":
    main()
