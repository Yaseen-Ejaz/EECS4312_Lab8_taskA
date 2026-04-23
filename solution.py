## Student Name: Yaseen Ejaz Ahmed
## Student ID: 221608583

"""
Task A: Appointment Timeslot Recommender (Stub)

In this lab, you will design and implement an Appointment Slot Recommender using an LLM assistant
as your primary programming collaborator.

You are asked to implement a Python module that recommends available meeting slots within a
defined working window.

The system must:
  • Accept working hours (start and end time).
  • Accept a list of existing busy intervals.
  • Accept a required meeting duration.
  • Accept an optional buffer time between meetings.
  • Optionally restrict suggestions to a candidate time window.
  • Return chronologically ordered appointment slots that satisfy all constraints.

The system must ensure that:
  • Suggested slots fall within working hours.
  • Suggested slots do not overlap busy intervals.
  • Buffer time is respected when evaluating availability.
  • Output ordering is deterministic under identical inputs.

The module must preserve the following invariants:
  • Returned slots must be at least as long as the required duration.
  • No returned slot may violate buffer constraints.
  • The returned list must reflect the current system state.

The system must correctly handle non-trivial scenarios such as:
  • Adjacent busy intervals.
  • Very small gaps between meetings.
  • Buffers eliminating otherwise valid availability.
  • Overlapping or unsorted busy intervals.
  • A meeting duration longer than any available gap.
  • No availability within the working window.

Output:
  The output consists of the next N valid appointment suggestions in chronological order.
  Behavior must be deterministic under ties (if any).

See the lab handout for full requirements.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, time
from typing import List, Optional, Tuple


# ---------------- Data Models ----------------

@dataclass(frozen=True)
class TimeWindow:
    """
    A daily time window.
    Assumption (unless stated otherwise in handout): non-wrapping window where start < end.
    """
    start: time
    end: time


@dataclass(frozen=True)
class BusyInterval:
    """
    A busy interval on the given day.
    Invariant: start < end
    """
    start: time
    end: time


@dataclass(frozen=True)
class Slot:
    """
    A recommended appointment slot.

    start_time is a time-of-day within the working window.
    Deterministic ordering: sort by start_time ascending.
    """
    start_time: time


class InfeasibleSchedule(Exception):
    """Raised when no valid slots can be produced (if required by handout)."""
    pass


# ---------------- Core Function ----------------

def suggest_slots(
    day: date,
    working_hours: TimeWindow,
    busy_intervals: List[BusyInterval],
    duration: timedelta,
    n: int,
    buffer: timedelta = timedelta(0),
    candidate_window: Optional[TimeWindow] = None
) -> List[Slot]:

    # Early exit for n = 0 or non-positive duration
    if n <= 0 or duration <= timedelta(0):
        return []

    # Helper to convert time -> datetime
    def to_dt(t: time) -> datetime:
        return datetime.combine(day, t)

    # Build working window
    work_start = to_dt(working_hours.start)
    work_end = to_dt(working_hours.end)

    if work_start >= work_end:
        return []

    # Apply candidate window intersection if provided
    if candidate_window:
        cand_start = to_dt(candidate_window.start)
        cand_end = to_dt(candidate_window.end)

        # Intersection
        work_start = max(work_start, cand_start)
        work_end = min(work_end, cand_end)

        if work_start >= work_end:
            return []

    # Normalize busy intervals: convert, apply buffer, clip to working window
    normalized_busy = []
    for b in busy_intervals:
        b_start = to_dt(b.start) - buffer
        b_end = to_dt(b.end) + buffer

        # Clip to working window
        b_start = max(b_start, work_start)
        b_end = min(b_end, work_end)

        if b_start < b_end:
            normalized_busy.append((b_start, b_end))

    # Sort and merge busy intervals
    normalized_busy.sort(key=lambda x: x[0])
    merged_busy = []

    for interval in normalized_busy:
        if not merged_busy:
            merged_busy.append(interval)
        else:
            last_start, last_end = merged_busy[-1]
            curr_start, curr_end = interval

            # Merge if overlapping or adjacent
            if curr_start <= last_end:
                merged_busy[-1] = (last_start, max(last_end, curr_end))
            else:
                merged_busy.append(interval)

    # Function to check if a slot overlaps any busy interval
    def is_available(start_dt: datetime, end_dt: datetime) -> bool:
        for b_start, b_end in merged_busy:
            # Overlap condition for [start, end)
            if not (end_dt <= b_start or start_dt >= b_end):
                return False
        return True

    # Generate slots with 1-minute granularity
    results = []
    current = work_start

    while current + duration <= work_end:
        end_time = current + duration

        if is_available(current, end_time):
            results.append(Slot(start_time=current.time()))
            if len(results) >= n:
                break

        current += timedelta(minutes=1)

    return results
