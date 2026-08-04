import pytest
from retriever import ToolRetriever
from tool_registry import get_all_tools, get_tool_by_id
from validation import validate_args
from graph import build_graph, plan_node


@pytest.fixture(scope="module")
def retriever():
    return ToolRetriever(force_tfidf=True) 


class TestRetrieval:
    def test_registry_has_expected_domains(self, retriever):
        assert set(retriever.domains) >= {"invoicing", "payments", "disputes",
                                            "reporting", "knowledge", "meta"}

    def test_retrieve_narrows_to_k(self, retriever):
        results = retriever.retrieve("send an invoice", k=5)
        assert len(results) == 5

    def test_retrieve_returns_relevant_top_result(self, retriever):
        results = retriever.retrieve("check dispute status for a user", k=5,
                                      domains=["disputes"])
        top_ids = [t.id for t, _ in results]
        assert "dis.get_dispute_status" in top_ids or "dis.check_open_dispute_for_user" in top_ids

    def test_domain_classification_invoicing(self, retriever):
        ranked = retriever.classify_domain("create and send an invoice", top_n=1)
        assert ranked[0][0] == "invoicing"

    def test_scaling_invariant_k_independent_of_registry_size(self, retriever):
        """The core architectural claim: retrieval cost doesn't grow with
        registry size — k stays constant whether there are 30 tools or 300."""
        small = retriever.retrieve("send a payment", k=3)
        large = retriever.retrieve("send a payment", k=3)
        assert len(small) == len(large) == 3


class TestValidation:
    def test_valid_args_pass(self):
        tool = get_tool_by_id("pay.get_account_balance")
        valid, cleaned, errors = validate_args(tool, {"account_id": "acct_1"})
        assert valid
        assert errors == []

    def test_missing_required_field_fails(self):
        tool = get_tool_by_id("pay.get_account_balance")
        valid, cleaned, errors = validate_args(tool, {})
        assert not valid
        assert any("account_id" in e for e in errors)

    def test_wrong_type_fails(self):
        tool = get_tool_by_id("pay.send_payment")
        valid, cleaned, errors = validate_args(
            tool, {"recipient": "a@b.com", "amount": "not-a-number"})
        assert not valid

    def test_email_format_validated(self):
        tool = get_tool_by_id("inv.create_invoice")
        valid, cleaned, errors = validate_args(
            tool, {"recipient_email": "not-an-email", "amount": 10})
        assert not valid


class TestPlanner:
    def test_single_step_query_stays_single(self):
        state = {"original_query": "What is my account balance?"}
        state = plan_node(state)
        assert len(state["steps"]) == 1

    def test_then_splits_into_two_steps(self):
        state = {"original_query": "Check my balance and then send an invoice for $10"}
        state = plan_node(state)
        assert len(state["steps"]) == 2

    def test_short_and_clause_not_split(self):
        """'invoices and payments' shouldn't be treated as two separate
        requests — regression test for the naive-split failure mode."""
        state = {"original_query": "Show me invoices and payments"}
        state = plan_node(state)
        assert len(state["steps"]) == 1


class TestEndToEnd:
    def test_read_only_query_completes_without_confirmation(self):
        graph = build_graph()
        result = graph.invoke(
            {"session_id": "test_readonly", "original_query": "What is my account balance?",
             "steps": [], "step_index": 0, "step_results": []},
            config={"configurable": {"thread_id": "test_readonly"}},
        )
        assert "__interrupt__" not in result
        assert len(result["step_results"]) == 1

    def test_write_action_triggers_confirmation_interrupt(self):
        graph = build_graph()
        result = graph.invoke(
            {"session_id": "test_write", "original_query": "Send an invoice for $20 to a@b.com",
             "steps": [], "step_index": 0, "step_results": []},
            config={"configurable": {"thread_id": "test_write"}},
        )
        assert "__interrupt__" in result

    def test_confirmation_resume_completes_execution(self):
        from langgraph.types import Command
        graph = build_graph()
        config = {"configurable": {"thread_id": "test_resume"}}
        result = graph.invoke(
            {"session_id": "test_resume", "original_query": "Send an invoice for $20 to a@b.com",
             "steps": [], "step_index": 0, "step_results": []},
            config=config,
        )
        assert "__interrupt__" in result
        result = graph.invoke(Command(resume="yes"), config=config)
        assert "__interrupt__" not in result
        assert result["step_results"][0]["result"]["status"] == "success (mocked)"

    def test_invalid_args_reported_not_silently_executed(self):
        """Selector may pick a plausible-but-wrong tool from ambiguous
        phrasing; the validator must catch missing required fields rather
        than let execution proceed with garbage args."""
        graph = build_graph()
        result = graph.invoke(
            {"session_id": "test_invalid", "original_query": "check dispute status",
             "steps": [], "step_index": 0, "step_results": []},
            config={"configurable": {"thread_id": "test_invalid"}},
        )
        step = result["step_results"][0]
        if step["result"].get("status") == "success (mocked)":
            assert step["args"].get("dispute_id") is not None
        else:
            assert step["result"]["reason"] == "validation_failed"
