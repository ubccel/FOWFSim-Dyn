"""Run many replays in parallel processes."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

from .replay import replay


def _replay_task(kwargs):
    return replay(**kwargs)


def run_many(tasks: list[dict], workers: int | None = None) -> list[dict]:
    """``tasks``: list of keyword dicts for :func:`replay`. Results keep the order."""
    if not tasks:
        return []
    workers = workers or min(len(tasks), max(1, (os.cpu_count() or 2) - 2))
    if workers == 1:
        return [_replay_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_replay_task, tasks))
