"""Quick command-line checks for Phase 1 schemas and mock tool execution."""

from pydantic import ValidationError

from backend.schemas import EnsembleDecision, Priority, RoutingQueue, TicketIntake, ToolResults
from backend.tools import FUNCTION_TOOLS, ToolCall, run_tool_calls


def main() -> None:
    """Exercise valid and invalid structured data plus tool success/failure paths."""
    ticket = TicketIntake(
        ticket_id="TKT-001",
        customer_id="CUS-001",
        order_id="ORD-1001",
        subject="Return request",
        message="I would like to return my recent order.",
        channel="email",
    )
    assert ticket.ticket_id == "TKT-001"
    assert ticket.received_at.tzinfo is not None

    decision = EnsembleDecision(
        priority=Priority.NORMAL,
        recommended_queue=RoutingQueue.RETURNS_MANAGEMENT,
        sla_hours=24,
        confidence=0.92,
        rationale="The customer is requesting a return within the listed window.",
    )
    assert decision.sla_hours == 24

    try:
        EnsembleDecision(
            priority="urgent",
            recommended_queue="returns_management",
            sla_hours=0,
            confidence=1.2,
            rationale="Invalid bounds should fail validation.",
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("Invalid ensemble values unexpectedly passed validation")

    try:
        ToolResults(tool_name="get_order", success=True, error="ambiguous outcome")
    except ValidationError:
        pass
    else:
        raise AssertionError("Ambiguous tool result unexpectedly passed validation")

    assert len(FUNCTION_TOOLS) == 2
    results = run_tool_calls(
        [
            ToolCall(name="get_order", arguments={"order_id": "ORD-1001"}),
            ToolCall(name="get_customer", arguments='{"customer_id":"CUS-001"}'),
            ToolCall(name="get_order", arguments={"order_id": "missing"}),
            ToolCall(name="get_order", arguments={"unexpected": "field"}),
        ]
    )
    assert results[0].success and results[0].data is not None
    assert results[0].data["status"] == "delivered"
    assert results[1].success and results[1].data is not None
    assert results[1].data["tier"] == "vip"
    assert not results[2].success and "not found" in (results[2].error or "")
    assert not results[3].success and "validation" in (results[3].error or "")

    print("Phase 1 verification passed: schemas, tool schemas, and dispatch paths.")


if __name__ == "__main__":
    main()
