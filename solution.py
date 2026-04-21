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

    if n <= 0 or duration <= timedelta(0):
        return []

    # Helper: combine date + time → datetime
    def dt(t: time) -> datetime:
        return datetime.combine(day, t)

    # Working window
    work_start = dt(working_hours.start)
    work_end = dt(working_hours.end)

    # Apply candidate window if provided (intersect)
    if candidate_window:
        cand_start = dt(candidate_window.start)
        cand_end = dt(candidate_window.end)
        work_start = max(work_start, cand_start)
        work_end = min(work_end, cand_end)

    if work_start >= work_end:
        return []

    # Step 1: Normalize busy intervals → datetime and clip to working window
    intervals = []
    for b in busy_intervals:
        start = dt(b.start)
        end = dt(b.end)

        # Skip invalid or irrelevant intervals
        if start >= end:
            continue

        # Clip to working window
        start = max(start, work_start)
        end = min(end, work_end)

        if start < end:
            intervals.append((start, end))

    # Step 2: Sort intervals
    intervals.sort(key=lambda x: x[0])

    # Step 3: Merge overlapping intervals
    merged = []
    for start, end in intervals:
        if not merged:
            merged.append([start, end])
        else:
            last_start, last_end = merged[-1]
            if start <= last_end:  # overlap or adjacent
                merged[-1][1] = max(last_end, end)
            else:
                merged.append([start, end])

    # Step 4: Apply buffer to merged intervals
    buffered = []
    for start, end in merged:
        buffered_start = start - buffer
        buffered_end = end + buffer

        # Clip again to working window
        buffered_start = max(buffered_start, work_start)
        buffered_end = min(buffered_end, work_end)

        if buffered_start < buffered_end:
            buffered.append((buffered_start, buffered_end))

    # Step 5: Merge again after buffering (buffers may cause overlaps)
    buffered.sort(key=lambda x: x[0])
    final_busy = []
    for start, end in buffered:
        if not final_busy:
            final_busy.append([start, end])
        else:
            last_start, last_end = final_busy[-1]
            if start <= last_end:
                final_busy[-1][1] = max(last_end, end)
            else:
                final_busy.append([start, end])

    # Step 6: Scan minute-by-minute for valid slots
    results = []
    step = timedelta(minutes=1)

    current = work_start

    while current + duration <= work_end and len(results) < n:
        slot_start = current
        slot_end = current + duration

        # Check overlap with any busy interval
        conflict = False
        for b_start, b_end in final_busy:
            # overlap check: [slot_start, slot_end) vs [b_start, b_end)
            if slot_start < b_end and slot_end > b_start:
                conflict = True
                break

        if not conflict:
            results.append(Slot(start_time=slot_start.time()))

        current += step

    return results
