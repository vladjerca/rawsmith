import time

import psutil

GB = 2**30
BASE_GB = 4.0
PER_PHOTO_GB = 4.0
LOW_SHARE = 0.12


def available_gb():
    return psutil.virtual_memory().available / GB


def workers_for_budget(limit, share):
    """Photos to run at once so the whole run stays within `share` of the memory free right now: BASE_GB for the models
    and GPU pool plus PER_PHOTO_GB each, both measured on 33 MP files. Never more than `limit`, never fewer than one."""
    budget = available_gb() * share
    return max(1, min(limit, int((budget - BASE_GB) / PER_PHOTO_GB)))


def wait_for_memory(poll_s=0.5, patience_s=60):
    """Holds back new work while the machine is short on memory, so other apps keep theirs. Gives up after patience_s,
    since the shortage may not be ours to clear."""
    floor = psutil.virtual_memory().total / GB * LOW_SHARE
    deadline = time.monotonic() + patience_s
    while available_gb() < floor and time.monotonic() < deadline:
        time.sleep(poll_s)
