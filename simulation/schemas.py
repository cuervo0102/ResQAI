from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AssessedIncident(BaseModel):
    id: str
    severity: Literal["high", "medium", "low"]
    priority: int = Field(ge=1)
    rationale: str


class Assessment(BaseModel):
    incidents: list[AssessedIncident]


class Critique(BaseModel):
    summary: str
    issues: list[str]
    suggestions: list[str]


class FieldEvent(BaseModel):
    # Asked for as required, because models skip optional fields; a missing quote still does not lose the event
    model_config = ConfigDict(json_schema_extra={"required": ["quote", "type"]})
    quote: str = ""
    type: Literal["road_closed", "ambulance_unavailable", "new_incident", "no_action"]
    language: str = ""
    location_hint: str = ""
    location_latin: str = ""
    ambulance_id: str = ""
    hospital_name: str = ""
    description: str = ""
    people_affected: int = 0
    confidence: Literal["high", "medium", "low"] = "medium"


class ParsedReport(BaseModel):
    events: list[FieldEvent]


class ExplainedIncident(BaseModel):
    incident_id: str
    text: str


class Explanation(BaseModel):
    overview: str
    incidents: list[ExplainedIncident]
