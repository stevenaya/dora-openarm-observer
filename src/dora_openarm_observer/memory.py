# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Keep the memory one observation frees for the next one, up to a bound."""

import ctypes

# glibc's mallopt parameters.
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
# Blocks up to this size come from the heap; glibc allows no larger value. The
# largest block an observation allocates, one camera's history rows at full size, is
# well below it.
MMAP_THRESHOLD_BYTES = 32 << 20
# Freed memory at the top of a heap is kept up to this much: more than one
# observation stacks (some 40 MB with five full-size rows of four cameras). The main
# thread and each decode thread have a heap of their own; measured, the
# process ended some 150 MB larger, at the same peak.
TRIM_THRESHOLD_BYTES = 64 << 20


def keep_freed_memory():
    """Tell glibc to keep the blocks an observation frees, so the next one reuses their pages.

    Every observation stacks its history rows into new arrays, megabytes each, and
    frees them once sent. By default glibc hands such blocks back to the
    system, and the next one takes a page fault on every page it writes:
    measured, that made stacking five full-size rows of four cameras take
    5.2 ms instead of 2.3 ms, and a whole observation 3.7 to 4.1 ms instead of 3.3
    (p99 7.4 to 8.2 ms instead of 5.5). Returns whether the allocator took the
    settings; another C library has no such switch and is left as it is.
    """
    mallopt = getattr(ctypes.CDLL(None), "mallopt", None)
    if mallopt is None:
        print("This C library has no mallopt; freed memory is not kept", flush=True)
        return False
    kept = bool(
        mallopt(_M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES)
        and mallopt(_M_TRIM_THRESHOLD, TRIM_THRESHOLD_BYTES)
    )
    if not kept:
        print("WARNING: the allocator refused to keep freed memory", flush=True)
    return kept
