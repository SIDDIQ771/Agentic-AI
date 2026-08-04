from typing import List, Dict, Any, Callable, Optional
from dataclasses import dataclass


@dataclass
class Param:
    name: str
    type: str
    description: str
    required: bool = True
    format: Optional[str] = None


@dataclass
class Tool:
    id: str
    domain: str
    name: str
    description: str
    params: List[Param]
    risk: str  # read | write | destructive
    executor: Callable[[Dict[str, Any]], Dict[str, Any]]

    def input_schema(self) -> Dict[str, Any]:
        props = {}
        for p in self.params:
            entry = {"type": p.type, "description": p.description}
            if p.format:
                entry["format"] = p.format
            props[p.name] = entry
        return {"type": "object", "properties": props,
                "required": [p.name for p in self.params if p.required]}

    def anthropic_tool_def(self) -> Dict[str, Any]:
        return {
            "name": self.id.replace(".", "__"),  # Anthropic tool names: no dots
            "description": self.description,
            "input_schema": self.input_schema(),
        }


TOOLS: List[Tool] = []
_BY_ANTHROPIC_NAME: Dict[str, Tool] = {}
_BY_ID: Dict[str, Tool] = {}


def register(id, domain, name, description, params, risk, executor):
    t = Tool(id=id, domain=domain, name=name, description=description,
             params=params, risk=risk, executor=executor)
    TOOLS.append(t)
    _BY_ANTHROPIC_NAME[t.id.replace(".", "__")] = t
    _BY_ID[t.id] = t
    return t


def get_tool_by_anthropic_name(name: str) -> Optional[Tool]:
    return _BY_ANTHROPIC_NAME.get(name)


def get_tool_by_id(tool_id: str) -> Optional[Tool]:
    return _BY_ID.get(tool_id)


def _mock_exec(tool_id):
    def _run(args):
        return {"status": "success (mocked)", "tool": tool_id, "args_used": args}
    return _run


# INVOICING

register("inv.create_invoice", "invoicing", "create_invoice",
    "Create a new invoice for a customer with an amount, currency, and due date.",
    [Param("recipient_email", "string", "Customer email address", format="email"),
     Param("amount", "number", "Invoice amount"),
     Param("currency", "string", "3-letter currency code, e.g. USD", required=False),
     Param("due_date", "string", "Due date (YYYY-MM-DD)", required=False)],
    "write", _mock_exec("inv.create_invoice"))

register("inv.send_invoice", "invoicing", "send_invoice",
    "Send an existing draft invoice to the recipient's email address.",
    [Param("invoice_id", "string", "ID of the draft invoice to send")],
    "write", _mock_exec("inv.send_invoice"))

register("inv.create_and_send_invoice", "invoicing", "create_and_send_invoice",
    "Create an invoice for a given amount and immediately email it to the recipient.",
    [Param("recipient_email", "string", "Customer email address", format="email"),
     Param("amount", "number", "Invoice amount"),
     Param("currency", "string", "3-letter currency code", required=False)],
    "write", _mock_exec("inv.create_and_send_invoice"))

register("inv.cancel_invoice", "invoicing", "cancel_invoice",
    "Cancel a draft or sent invoice before it is paid.",
    [Param("invoice_id", "string", "ID of the invoice to cancel")],
    "destructive", _mock_exec("inv.cancel_invoice"))

register("inv.get_invoice_status", "invoicing", "get_invoice_status",
    "Check whether an invoice is draft, sent, paid, or overdue.",
    [Param("invoice_id", "string", "ID of the invoice to check")],
    "read", _mock_exec("inv.get_invoice_status"))

register("inv.list_invoices", "invoicing", "list_invoices",
    "List invoices for a customer within a date range.",
    [Param("customer_id", "string", "Customer identifier"),
     Param("start_date", "string", "Start date (YYYY-MM-DD)", required=False),
     Param("end_date", "string", "End date (YYYY-MM-DD)", required=False)],
    "read", _mock_exec("inv.list_invoices"))

register("inv.download_invoice_pdf", "invoicing", "download_invoice_pdf",
    "Generate and download a PDF copy of an invoice.",
    [Param("invoice_id", "string", "ID of the invoice")],
    "read", _mock_exec("inv.download_invoice_pdf"))

register("inv.apply_invoice_discount", "invoicing", "apply_invoice_discount",
    "Apply a percentage or flat discount to a draft invoice.",
    [Param("invoice_id", "string", "ID of the invoice"),
     Param("discount_value", "number", "Discount amount or percentage"),
     Param("discount_type", "string", "Either 'flat' or 'percentage'")],
    "write", _mock_exec("inv.apply_invoice_discount"))

register("inv.set_recurring_invoice", "invoicing", "set_recurring_invoice",
    "Configure an invoice to recur automatically on a schedule.",
    [Param("invoice_id", "string", "ID of the invoice"),
     Param("frequency", "string", "e.g. 'weekly', 'monthly'")],
    "write", _mock_exec("inv.set_recurring_invoice"))


# PAYMENTS

register("pay.send_payment", "payments", "send_payment",
    "Send a payment of a specified amount to a recipient's account or email.",
    [Param("recipient", "string", "Recipient email or account ID"),
     Param("amount", "number", "Amount to send"),
     Param("currency", "string", "3-letter currency code", required=False)],
    "destructive", _mock_exec("pay.send_payment"))

register("pay.request_payment", "payments", "request_payment",
    "Request a payment from another user for a given amount.",
    [Param("from_user", "string", "User to request payment from"),
     Param("amount", "number", "Amount requested")],
    "write", _mock_exec("pay.request_payment"))

register("pay.refund_payment", "payments", "refund_payment",
    "Refund a previously completed payment, fully or partially.",
    [Param("payment_id", "string", "ID of the payment to refund"),
     Param("amount", "number", "Amount to refund", required=False)],
    "destructive", _mock_exec("pay.refund_payment"))

register("pay.get_payment_status", "payments", "get_payment_status",
    "Check the current status of a payment: pending, completed, failed, reversed.",
    [Param("payment_id", "string", "ID of the payment")],
    "read", _mock_exec("pay.get_payment_status"))

register("pay.list_transactions", "payments", "list_transactions",
    "List all payment transactions for an account within a date range.",
    [Param("account_id", "string", "Account identifier"),
     Param("start_date", "string", "Start date", required=False),
     Param("end_date", "string", "End date", required=False)],
    "read", _mock_exec("pay.list_transactions"))

register("pay.get_total_sales_volume", "payments", "get_total_sales_volume",
    "Calculate total sales volume (sum of completed payments received) over a period.",
    [Param("account_id", "string", "Account identifier"),
     Param("period", "string", "e.g. 'last_month', 'this_month', 'YYYY-MM'")],
    "read", _mock_exec("pay.get_total_sales_volume"))

register("pay.get_account_balance", "payments", "get_account_balance",
    "Retrieve the current available balance of an account.",
    [Param("account_id", "string", "Account identifier")],
    "read", _mock_exec("pay.get_account_balance"))

register("pay.get_exchange_rate", "payments", "get_exchange_rate",
    "Look up the current exchange rate between two currencies.",
    [Param("from_currency", "string", "Source currency code"),
     Param("to_currency", "string", "Target currency code")],
    "read", _mock_exec("pay.get_exchange_rate"))


# DISPUTES

register("dis.open_dispute", "disputes", "open_dispute",
    "File a new dispute against a transaction on behalf of a user.",
    [Param("payment_id", "string", "ID of the disputed payment"),
     Param("reason", "string", "Reason for the dispute")],
    "write", _mock_exec("dis.open_dispute"))

register("dis.get_dispute_status", "disputes", "get_dispute_status",
    "Check the current status of an open dispute: under review, resolved, escalated.",
    [Param("dispute_id", "string", "ID of the dispute")],
    "read", _mock_exec("dis.get_dispute_status"))

register("dis.list_disputes_for_user", "disputes", "list_disputes_for_user",
    "List all disputes, open or closed, associated with a given user.",
    [Param("user_id", "string", "User identifier")],
    "read", _mock_exec("dis.list_disputes_for_user"))

register("dis.check_open_dispute_for_user", "disputes", "check_open_dispute_for_user",
    "Check whether a specific user currently has any open (unresolved) dispute.",
    [Param("user_id", "string", "User identifier")],
    "read", _mock_exec("dis.check_open_dispute_for_user"))

register("dis.respond_to_dispute", "disputes", "respond_to_dispute",
    "Submit evidence or a written response to an open dispute.",
    [Param("dispute_id", "string", "ID of the dispute"),
     Param("response_text", "string", "Evidence or response content")],
    "write", _mock_exec("dis.respond_to_dispute"))

register("dis.close_dispute", "disputes", "close_dispute",
    "Close a dispute, marking it resolved.",
    [Param("dispute_id", "string", "ID of the dispute"),
     Param("resolution", "string", "Resolution summary")],
    "destructive", _mock_exec("dis.close_dispute"))


# REPORTING

register("rep.generate_sales_report", "reporting", "generate_sales_report",
    "Generate a sales report summarizing revenue over a date range.",
    [Param("account_id", "string", "Account identifier"),
     Param("start_date", "string", "Start date"),
     Param("end_date", "string", "End date")],
    "read", _mock_exec("rep.generate_sales_report"))

register("rep.get_monthly_summary", "reporting", "get_monthly_summary",
    "Get a summary of revenue, refunds, and disputes for a given month.",
    [Param("account_id", "string", "Account identifier"),
     Param("month", "string", "Month, e.g. '2026-07'")],
    "read", _mock_exec("rep.get_monthly_summary"))

register("rep.get_top_customers", "reporting", "get_top_customers",
    "List the top customers by total spend within a period.",
    [Param("account_id", "string", "Account identifier"),
     Param("period", "string", "Period identifier"),
     Param("limit", "integer", "Max number of customers to return", required=False)],
    "read", _mock_exec("rep.get_top_customers"))

register("rep.compare_periods", "reporting", "compare_periods",
    "Compare sales volume between two different date ranges.",
    [Param("account_id", "string", "Account identifier"),
     Param("period_a", "string", "First period"),
     Param("period_b", "string", "Second period")],
    "read", _mock_exec("rep.compare_periods"))


# KNOWLEDGE / META — RAG and System Search are regular tools, same registry

def _rag_exec(args):
    from rag_tool import search_knowledge_base
    return search_knowledge_base(args.get("query", ""))


def _sys_search_exec(args):
    from system_search_tool import search_system_capabilities
    from retriever import get_shared_retriever
    return search_system_capabilities(args.get("query", ""), get_shared_retriever())


def _sys_status_exec(args):
    from system_search_tool import check_request_status
    from session_store import get_session
    return check_request_status(get_session(args.get("_session_id", "default")))


register("kb.search_knowledge_base", "knowledge", "search_knowledge_base",
    "Answer informational questions about product documentation, refund "
    "policy, dispute process, fee structure, invoicing guide, or api rate "
    "limits. Use for 'what is your policy' or 'how does X work' style "
    "questions, not for performing an action.",
    [Param("query", "string", "The user's informational question")],
    "read", _rag_exec)

register("sys.search_system_capabilities", "meta", "search_system_capabilities",
    "Search what tools, actions, or capabilities the system currently has "
    "available, e.g. what tools exist for managing invoices.",
    [Param("query", "string", "What capability the user is asking about")],
    "read", _sys_search_exec)

register("sys.check_request_status", "meta", "check_request_status",
    "Check the status or result of the user's last request or pending "
    "action in this conversation/session.",
    [], "read", _sys_status_exec)


def get_all_tools() -> List[Tool]:
    return TOOLS
