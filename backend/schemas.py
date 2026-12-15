from typing import Literal, Optional
from pydantic import BaseModel, Field


# 1. Structured Output for the Intake Agent (parses raw customer text)
class TicketIntake(BaseModel):
    order_id: Optional[str] = Field(
        default=None,
        description="Extracted order ID (e.g., 'ORD-9821'), or None if not mentioned."
    )
    customer_email: Optional[str] = Field(
        default=None,
        description="Extracted customer email if present in the message."
    )
    issue_category: Literal["damaged_item", "late_delivery", "wrong_item", "refund_request", "general_inquiry"] = Field(
        description="Primary category of the customer's issue."
    )
    sentiment_score: int = Field(
        ge=1, le=10,
        description="Customer frustration/urgency level from 1 (calm) to 10 (furious/threatening churn)."
    )
    requested_resolution: Literal["refund", "replacement", "status_update", "escalation"] = Field(
        description="What the customer is explicitly or implicitly asking for."
    )
    summary: str = Field(
        description="A concise 1-sentence summary of the customer's core problem."
    )


# 2. Structured Output for the Tool-Calling Agent (order & customer lookup)
class ToolResults(BaseModel):
    order_found: bool = Field(default=False, description="True if a matching order was found.")
    order_details: dict = Field(default_factory=dict, description="Order record returned by get_order_status.")
    customer_details: dict = Field(default_factory=dict, description="Customer profile returned by get_customer_tier.")


# 3. Structured Output for Ensemble Model A (Sentiment & Urgency Evaluator)
class SentimentAssessment(BaseModel):
    urgency_score: int = Field(ge=1, le=10, description="Urgency score from 1 to 10.")
    churn_risk: Literal["low", "medium", "high"] = Field(description="Likelihood of losing the customer.")
    reasoning: str = Field(description="Brief justification for the urgency score.")


# 4. Structured Output for Ensemble Model B (Policy & Financial Risk Evaluator)
class PolicyAssessment(BaseModel):
    compliance_score: int = Field(ge=1, le=10, description="How strongly company policy supports the customer's request (1-10).")
    eligible_for_auto_approval: bool = Field(description="True if policy clearly allows automatic refund/replacement.")
    applicable_policy_id: str = Field(description="The ID of the most relevant policy rule (e.g., 'POL-001').")
    reasoning: str = Field(description="Brief explanation referencing the retrieved policy and order details.")


# 5. Final Combined Output returned by the Triage Pipeline to FastAPI / Angular
class TriageResult(BaseModel):
    ticket_id: str
    intake: TicketIntake
    tool_results: ToolResults
    retrieved_policies: list[dict]
    sentiment_assessment: SentimentAssessment
    policy_assessment: PolicyAssessment
    final_priority_score: float = Field(description="Weighted ensemble score from 1.0 to 10.0.")
    routing_decision: Literal["Auto-Refund / Replace", "Escalate to Tier-2", "Standard Support Queue"]
    drafted_reply: str = Field(description="Polite, policy-accurate response ready to send to the customer.")
    execution_logs: list[str] = Field(default_factory=list, description="Step-by-step trace of agent actions.")