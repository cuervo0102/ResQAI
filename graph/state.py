import operator
from typing import Annotated, TypedDict


class DisasterState(TypedDict, total=False):
    incidents: list
    closed_roads: list
    assignments: list
    unreachable_ids: list
    validation_errors: list
    critic_feedback: dict
    approved: bool
    used_fallback: bool
    iteration: int
    assessment_source: str
    metrics: dict
    baseline_metrics: dict
    escalations: list
    report: str
    log: Annotated[list, operator.add]
    inefficient: bool   
    previous_assignments: list  