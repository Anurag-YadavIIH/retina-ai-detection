# utils/timing.py
#
# Per-stage timing for one request, sent back in the standard Server-Timing
# HTTP header so it shows up in the browser's developer tools (Network tab,
# Timing) without any extra logging. Used to find where the time goes on the
# hosting server, whose CPU is slower than a laptop's.
#
# Usage:
#     timing.start()
#     with timing.stage("classifier"):
#         ...
#     response.headers["Server-Timing"] = timing.header(threads)
#
# Each request thread has its own record, so parallel requests (Flask's
# development server, gunicorn threads) never mix their numbers. Outside a
# request, stage() does nothing.

import threading
import time
from contextlib import contextmanager

from utils.runtime import cpu_limit

_local = threading.local()


def start():
    _local.stages = []


@contextmanager
def stage(name):
    begin = time.perf_counter()
    try:
        yield
    finally:
        stages = getattr(_local, "stages", None)
        if stages is not None:
            stages.append((name, (time.perf_counter() - begin) * 1000))


def header(threads):
    """The Server-Timing value: one entry per stage in milliseconds, plus the CPU setup."""
    parts = [f"{name};dur={ms:.0f}" for name, ms in getattr(_local, "stages", None) or []]
    parts.append(f'env;desc="cpus={cpu_limit()} threads={threads}"')
    _local.stages = None
    return ", ".join(parts)
