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
#     response.headers["Server-Timing"] = timing.header()
#
# Each request thread has its own record, so parallel requests (Flask's
# development server, gunicorn threads) never mix their numbers. Outside a
# request, stage() does nothing.

import os
import threading
import time
from contextlib import contextmanager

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


def cpu_limit():
    """CPUs this process may really use: the container's CPU quota if set, else the CPUs it is allowed on."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:   # Windows and macOS
        return os.cpu_count()


def header(threads):
    """The Server-Timing value: one entry per stage in milliseconds, plus the CPU setup."""
    parts = [f"{name};dur={ms:.0f}" for name, ms in getattr(_local, "stages", None) or []]
    parts.append(f'env;desc="cpus={cpu_limit()} threads={threads}"')
    _local.stages = None
    return ", ".join(parts)
