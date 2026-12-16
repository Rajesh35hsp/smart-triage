import json
import os
import threading
import uuid
from typing import Callable, Optional
from dotenv import load_dotenv
from openai import OpenAI, api_key
import urllib

from backend.schemas import (
    TicketIntake,
    ToolResults,
    SentimentAssessment,
    PolicyAssessment,
    TriageResult,
)
from backend.tools import AVAILABLE_TOOLS, TOOLS_SCHEMA
from backend.rag import retrieve_relevant_policies

# Load environment variables from .env for local execution
load_dotenv()

# Model configuration (defaults to your local/container Ollama instance)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
FAST_MODEL = os.getenv("FAST_MODEL", "llama3.2:latest")
REASONING_MODEL = os.getenv("REASONING_MODEL", "llama3.2:latest")


# def get_openai_client() -> OpenAI:
#     """Initializes the OpenAI-compatible client pointed at Ollama."""
#     api_key = os.getenv("OPENAI_API_KEY", "ollama")
#     return OpenAI(base_url=OLLAMA_BASE_URL, api_key=api_key)

def get_openai_client(log: Optional[Callable[[str], None]] = None) -> OpenAI:
    """Initializes the OpenAI client and logs '.' every 1s (up to 5 mins) while Ollama loads."""
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    client = OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key=api_key,
        timeout=300.0,
        max_retries=1,
    )

    if not log:
        return client

    ollama_root = OLLAMA_BASE_URL.removesuffix("/v1").rstrip("/")
    log(f"Connecting to LLM endpoint ({OLLAMA_BASE_URL})...")

    # 1. Quick check to see if the model is already warm in memory
    is_warm = False
    try:
        with urllib.request.urlopen(f"{ollama_root}/api/ps", timeout=3) as resp:
            running = json.loads(resp.read().decode("utf-8")).get("models", [])
            is_warm = any(FAST_MODEL in m.get("name", "") for m in running)
    except Exception:
        pass

    if is_warm:
        log(f"Ollama ready: '{FAST_MODEL}' is already warm in memory.")
        return client

    # 2. Cold start: trigger a 1-token warmup call in a background thread
    log(f"Ollama loading '{FAST_MODEL}' into GPU/RAM. Cold start will take 2 mins ...")
    warmup_error: list[Exception] = []

    def _warm_model() -> None:
        try:
            client.chat.completions.create(
                model=FAST_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
        except Exception as exc:
            warmup_error.append(exc)

    worker = threading.Thread(target=_warm_model, daemon=True)
    worker.start()

    # 3. Poll every 1 second for up to 300 seconds (5 minutes) and emit "."
    for _ in range(300):
        worker.join(timeout=1.0)
        if not worker.is_alive():
            break
        log(".")

    if worker.is_alive():
        raise TimeoutError(f"Ollama did not finish loading '{FAST_MODEL}' within 5 minutes.")
    if warmup_error:
        raise warmup_error[0]

    log(f"Ollama ready: '{FAST_MODEL}' loaded into memory!")
    return client


# ---------------------------------------------------------------------------
# 1. STRUCTURED OUTPUT AGENT: Intake Parser
# ---------------------------------------------------------------------------
def parse_ticket_intake(client: OpenAI, raw_text: str) -> TicketIntake:
    """Extracts structured TicketIntake fields from raw unstructured customer text."""
    completion = client.beta.chat.completions.parse(
        model=FAST_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert e-commerce support intake parser. "
                    "Extract structured ticket details accurately from the customer's message."
                ),
            },
            {"role": "user", "content": raw_text},
        ],
        response_format=TicketIntake,
        temperature=0.0,
    )
    return completion.choices[0].message.parsed


# ---------------------------------------------------------------------------
# 2. TOOL-CALLING AGENT: Order & Customer Lookup
# ---------------------------------------------------------------------------
def run_tool_lookup_agent(
    client: OpenAI,
    intake: TicketIntake,
    log: Callable[[str], None],
) -> ToolResults:
    """Uses LLM tool calling to fetch order status and chain into customer tier lookup."""
    if not intake.order_id:
        log("Tool Agent: No order_id found in ticket. Skipping database lookup.")
        return ToolResults(order_found=False, order_details={}, customer_details={})

    messages = [
        {
            "role": "system",
            "content": (
                "You are a support database lookup agent. Given an order ID, call get_order_status. "
                "If the order contains a customer_id, also call get_customer_tier to retrieve their loyalty tier. "
                "Once you have gathered both (or confirmed the order does not exist), respond with a brief summary."
            ),
        },
        {
            "role": "user",
            "content": f"Look up order details and customer loyalty tier for order ID: {intake.order_id}",
        },
    ]

    collected_order: dict = {}
    collected_customer: dict = {}

    # Allow up to 4 tool-calling turns so the model can chain get_order_status -> get_customer_tier
    for _ in range(4):
        response = client.chat.completions.create(
            model=FAST_MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.0,
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            break

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)
            log(f"Tool Agent -> Calling `{fn_name}({fn_args})`")

            tool_fn = AVAILABLE_TOOLS.get(fn_name)
            result_str = tool_fn(**fn_args) if tool_fn else json.dumps({"error": "Unknown tool"})
            result_data = json.loads(result_str)

            if fn_name == "get_order_status" and "error" not in result_data:
                collected_order = result_data
            elif fn_name == "get_customer_tier" and "error" not in result_data:
                collected_customer = result_data

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_str,
                }
            )

    return ToolResults(
        order_found=bool(collected_order),
        order_details=collected_order,
        customer_details=collected_customer,
    )


# ---------------------------------------------------------------------------
# 3. ENSEMBLE MEMBER A: Sentiment & Urgency Evaluator (Fast Model)
# ---------------------------------------------------------------------------
def evaluate_sentiment_model(
    client: OpenAI,
    raw_text: str,
    intake: TicketIntake,
    tool_results: ToolResults,
) -> SentimentAssessment:
    """Ensemble Member A: Evaluates emotional urgency and customer churn risk."""
    context = (
        f"Customer Message: {raw_text}\n"
        f"Parsed Sentiment Score: {intake.sentiment_score}/10\n"
        f"Customer Profile: {json.dumps(tool_results.customer_details)}"
    )
    completion = client.beta.chat.completions.parse(
        model=FAST_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Ensemble Judge A (Customer Retention Specialist). "
                    "Assess customer urgency (1-10) and churn risk based on tone, frustration, and VIP status."
                ),
            },
            {"role": "user", "content": context},
        ],
        response_format=SentimentAssessment,
        temperature=0.1,
    )
    return completion.choices[0].message.parsed


# ---------------------------------------------------------------------------
# 4. ENSEMBLE MEMBER B: Policy & Financial Risk Auditor (Reasoning Model)
# ---------------------------------------------------------------------------
def evaluate_policy_model(
    client: OpenAI,
    intake: TicketIntake,
    tool_results: ToolResults,
    policies: list[dict],
) -> PolicyAssessment:
    """Ensemble Member B: Audits policy compliance, return windows, and dollar limits."""
    context = (
        f"Issue Category: {intake.issue_category}\n"
        f"Requested Resolution: {intake.requested_resolution}\n"
        f"Order Details: {json.dumps(tool_results.order_details)}\n"
        f"Customer Details: {json.dumps(tool_results.customer_details)}\n"
        f"Retrieved Company Policies:\n{json.dumps(policies, indent=2)}"
    )
    completion = client.beta.chat.completions.parse(
        model=REASONING_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Ensemble Judge B (Policy Compliance & Risk Auditor). "
                    "Strictly compare the order's delivery days, dollar amount, and customer tier against the retrieved policies. "
                    "Set eligible_for_auto_approval=True ONLY if the policy clearly permits automatic approval."
                ),
            },
            {"role": "user", "content": context},
        ],
        response_format=PolicyAssessment,
        temperature=0.0,
    )
    return completion.choices[0].message.parsed


# ---------------------------------------------------------------------------
# 5. RESPONSE DRAFTER AGENT
# ---------------------------------------------------------------------------
def draft_customer_reply(
    client: OpenAI,
    intake: TicketIntake,
    tool_results: ToolResults,
    policy_eval: PolicyAssessment,
    routing_decision: str,
) -> str:
    """Generates a clear, empathetic, policy-accurate response for the support agent to send."""
    prompt = (
        f"Customer Summary: {intake.summary}\n"
        f"Customer Details: {json.dumps(tool_results.customer_details)}\n"
        f"Order Details: {json.dumps(tool_results.order_details)}\n"
        f"Routing Decision: {routing_decision}\n"
        f"Policy Reasoning ({policy_eval.applicable_policy_id}): {policy_eval.reasoning}\n\n"
        "Write a concise, helpful email reply to the customer explaining the next step clearly."
    )
    response = client.chat.completions.create(
        model=FAST_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful, professional customer support representative. Keep replies concise and clear.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 6. MASTER ORCHESTRATOR (Runs the full pipeline & emits step logs)
# ---------------------------------------------------------------------------
def run_triage_pipeline(
    raw_text: str,
    on_log: Optional[Callable[[str], None]] = None,
) -> TriageResult:
    """Executes the end-to-end multi-agent triage workflow."""
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)
        if on_log:
            on_log(message)

    
    ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
    log(f"[{ticket_id}] Starting SmartTriage pipeline...")
    client = get_openai_client(log=log)

    # Step 1: Structured Intake Parsing
    log("Agent 1 (Intake Parser): Extracting structured schema via Pydantic...")
    intake = parse_ticket_intake(client, raw_text)
    log(f"Intake Parsed -> Category: '{intake.issue_category}', Order: '{intake.order_id}', Sentiment: {intake.sentiment_score}/10")

    # Step 2: Tool Calling for Order & Customer DB Lookup
    log("Agent 2 (Tool Agent): Querying order and customer tools...")
    tool_results = run_tool_lookup_agent(client, intake, log)
    if tool_results.order_found:
        log(f"Tool Agent -> Found {tool_results.order_details.get('item')} (${tool_results.order_details.get('amount_usd')}), Tier: {tool_results.customer_details.get('tier', 'Unknown')}")

    # Step 3: RAG Policy Retrieval from ChromaDB
    rag_query = f"{intake.issue_category}: {intake.summary}"
    log(f"Agent 3 (RAG Specialist): Searching ChromaDB for '{rag_query}'...")
    policies = retrieve_relevant_policies(rag_query, top_k=2)
    policy_ids = [p["policy_id"] for p in policies]
    log(f"RAG Specialist -> Retrieved policies: {policy_ids}")

    # Step 4: Multi-Model Ensemble Evaluation
    log(f"Ensemble Judge A ({FAST_MODEL}): Evaluating customer urgency & churn risk...")
    sentiment_eval = evaluate_sentiment_model(client, raw_text, intake, tool_results)
    log(f"Judge A Result -> Urgency: {sentiment_eval.urgency_score}/10, Churn Risk: {sentiment_eval.churn_risk}")

    log(f"Ensemble Judge B ({REASONING_MODEL}): Auditing policy compliance & eligibility...")
    policy_eval = evaluate_policy_model(client, intake, tool_results, policies)
    log(f"Judge B Result -> Compliance: {policy_eval.compliance_score}/10, Auto-Approve: {policy_eval.eligible_for_auto_approval} ({policy_eval.applicable_policy_id})")

    # Step 5: Deterministic Ensemble Aggregation & Routing
    final_priority = round((0.4 * sentiment_eval.urgency_score) + (0.6 * policy_eval.compliance_score), 2)

    if not tool_results.order_found:
        routing_decision = "Standard Support Queue"
    elif policy_eval.eligible_for_auto_approval and sentiment_eval.churn_risk != "high":
        routing_decision = "Auto-Refund / Replace"
    elif final_priority >= 7.0 or sentiment_eval.churn_risk == "high" or tool_results.customer_details.get("tier") == "VIP":
        routing_decision = "Escalate to Tier-2"
    else:
        routing_decision = "Standard Support Queue"

    log(f"Ensemble Aggregator -> Priority Score: {final_priority}/10 | Decision: {routing_decision}")

    # Step 6: Draft Final Reply
    log("Agent 4 (Response Drafter): Generating customer response...")
    drafted_reply = draft_customer_reply(client, intake, tool_results, policy_eval, routing_decision)
    log(f"[{ticket_id}] Pipeline complete.")

    return TriageResult(
        ticket_id=ticket_id,
        intake=intake,
        tool_results=tool_results,
        retrieved_policies=policies,
        sentiment_assessment=sentiment_eval,
        policy_assessment=policy_eval,
        final_priority_score=final_priority,
        routing_decision=routing_decision,
        drafted_reply=drafted_reply,
        execution_logs=logs,
    )

if __name__ == "__main__":
    # Example usage of the triage pipeline
    sample_text = (
        "Hi, I received my order (ORD-9821) yesterday, but the headphones are broken and the box was damaged. "
        "I need a replacement or refund ASAP. This is really frustrating!"
    )
    result = run_triage_pipeline(sample_text, on_log=print)
    print("\nFinal Triage Result:")
    print(json.dumps(result.dict(), indent=2))