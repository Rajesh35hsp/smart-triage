export interface SampleTicket {
  label: string;
  raw_text: string;
}

export interface TicketIntake {
  order_id: string | null;
  customer_email: string | null;
  issue_category: string;
  sentiment_score: number;
  requested_resolution: string;
  summary: string;
}

export interface ToolResults {
  order_found: boolean;
  order_details: Record<string, any>;
  customer_details: Record<string, any>;
}

export interface RetrievedPolicy {
  policy_id: string;
  title: string;
  category: string;
  content: string;
  similarity_score: number;
}

export interface SentimentAssessment {
  urgency_score: number;
  churn_risk: 'low' | 'medium' | 'high';
  reasoning: string;
}

export interface PolicyAssessment {
  compliance_score: number;
  eligible_for_auto_approval: boolean;
  applicable_policy_id: string;
  reasoning: string;
}

export interface TriageResult {
  ticket_id: string;
  intake: TicketIntake;
  tool_results: ToolResults;
  retrieved_policies: RetrievedPolicy[];
  sentiment_assessment: SentimentAssessment;
  policy_assessment: PolicyAssessment;
  final_priority_score: number;
  routing_decision: 'Auto-Refund / Replace' | 'Escalate to Tier-2' | 'Standard Support Queue';
  drafted_reply: string;
  execution_logs: string[];
}
