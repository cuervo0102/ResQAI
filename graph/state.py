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
    used_fallback: bool        # the final plan comes from the solver although the LLM was asked
    fallback_reason: str       # why, in one sentence ("" when the LLM made the plan)
    dispatch_failures: int     # how many times the LLM dispatch agent crashed
    iteration: int
    assessment_source: str
    metrics: dict
    baseline_metrics: dict
    escalations: list
    report: str
    log: Annotated[list, operator.add]
    inefficient: bool   
    previous_assignments: list  