from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class TicketClassification(BaseModel):
    category: Literal["billing", "technical", "account", "general"] = Field(
        description="Primary category of the support ticket"
    )
    urgency: int = Field(
        ge=1, le=5,
        description="Urgency score 1 (low, routine question) to 5 (critical, data loss or outage)"
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"] = Field(
        description="Overall customer sentiment detected in the ticket"
    )
    summary: str = Field(
        description="One concise sentence summarising the customer's core issue"
    )


_SYSTEM = """You are a support ticket classifier for a B2B SaaS company.
Analyse the ticket and return a structured classification.

Categories:
- billing   → charges, refunds, invoices, subscriptions, payment failures
- technical → bugs, API errors, integrations, performance, webhooks
- account   → login, password reset, 2FA, team management, permissions
- general   → feature requests, onboarding questions, how-to queries

Urgency scale:
1 = Routine question, no time pressure
2 = Minor inconvenience
3 = Workflow disruption, moderate frustration
4 = Service impaired or customer clearly angry
5 = Critical: data loss, outage, payment suspended, or extremely hostile tone"""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM),
    ("human", "Classify this support ticket:\n\n{ticket}"),
])


def classify_ticket(ticket_text: str) -> TicketClassification:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = _PROMPT | llm.with_structured_output(TicketClassification)
    return chain.invoke({"ticket": ticket_text})
