
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Priority = Literal["P1", "P2", "P3"]
Status = Literal["open", "review", "resolved"]


class TicketCreate(BaseModel):
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(default="", max_length=100_000)
    requester: str | None = Field(default=None, max_length=255)
    external_id: str | None = Field(default=None, max_length=255)
    labels: list[str] = Field(default_factory=list)


class ClassifyRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(default="", max_length=100_000)
    source: str = "api"
    labels: list[str] = Field(default_factory=list)


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    kind: str
    actor: str
    detail: dict[str, Any]


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    external_id: str | None
    subject: str
    body: str
    requester: str | None
    created_at: datetime
    updated_at: datetime
    status: str
    category: str | None
    priority: str | None
    team: str | None
    assignee: str | None
    predicted: dict[str, Any]
    routing: dict[str, Any]
    extracted: dict[str, Any]
    model_version: str | None
    overridden: bool
    duplicate_of_id: int | None
    duplicate_score: float | None
    sla_due_at: datetime | None
    sla_breached: bool
    first_response_at: datetime | None
    events: list[EventOut] = []


class TicketSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    subject: str
    status: str
    team: str | None
    priority: str | None
    category: str | None
    assignee: str | None
    created_at: datetime
    sla_due_at: datetime | None
    sla_breached: bool
    duplicate_of_id: int | None


class OverrideRequest(BaseModel):
    team: str | None = None
    priority: Priority | None = None
    category: str | None = None
    assignee: str | None = None
    actor: str = "agent"
    note: str | None = Field(default=None, max_length=2000)


class StatusUpdate(BaseModel):
    status: Status | None = None
    responded: bool = False
    actor: str = "agent"


class IngestResponse(BaseModel):
    ticket_id: int
    created: bool
    status: str
    team: str | None
    priority: str | None
    assignee: str | None
    duplicate_of_id: int | None


class QueueCount(BaseModel):
    team: str
    open: int
    review: int
    breached: int
    p1: int


class SweepResult(BaseModel):
    breached: list[int]
