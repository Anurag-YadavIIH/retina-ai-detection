# utils/runtime.py
#
# How many CPU threads ONNX Runtime should use on this server.
#
# Default: one thread per CPU the server really has, at most 4. Measured on
# Vercel (2 CPUs): the U-Net took 2.7 to 2.9 s per photo on 1 thread. On a
# 2-CPU test machine, 2 threads made the whole prediction 1.7 times faster
# (2.07 to 1.21 s) with identical results and the same peak memory. Render's
# free plan has 0.1 CPU, so it gets 1 thread. Set ORT_THREADS to override.

import os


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
        return os.cpu_count() or 1


def ort_threads():
    setting = os.environ.get("ORT_THREADS", "").strip()
    if setting:
        return max(1, int(setting))
    return max(1, min(4, int(cpu_limit())))
