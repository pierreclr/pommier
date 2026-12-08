#!/usr/bin/env python3
"""Measures the sequential read speed of this Mac's disk, file cache bypassed.

Reads up to 2 GiB of the largest file found under the given path (default: Pommier's data
folder, where the model lives), in 8 MiB blocks. Standard library only.

    python3 scripts/measure-disk.py [file-or-folder]

On an iPad, use the app's `diskspeed` development command instead (docs/measurements/README.md).
"""
import fcntl
import os
import sys
import time

F_NOCACHE = 48  # macOS: do not keep what is read in the file cache
BLOCK = 8 << 20
LIMIT = 2 << 30


def largest_file(path):
    if os.path.isfile(path):
        return path
    best, best_size = None, 0
    for folder, _, names in os.walk(path):
        for name in names:
            full = os.path.join(folder, name)
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            if size > best_size:
                best, best_size = full, size
    return best


def main():
    default = os.path.expanduser("~/Library/Application Support/Pommier")
    target = largest_file(sys.argv[1] if len(sys.argv) > 1 else default)
    if target is None or os.path.getsize(target) < 64 << 20:
        sys.exit("no large file to read: pass a file or folder holding at least 64 MiB")
    size = os.path.getsize(target)
    descriptor = os.open(target, os.O_RDONLY)
    fcntl.fcntl(descriptor, F_NOCACHE, 1)
    total, started = 0, time.monotonic()
    while total < min(size, LIMIT):
        block = os.read(descriptor, BLOCK)
        if not block:
            break
        total += len(block)
    seconds = time.monotonic() - started
    os.close(descriptor)
    print("read %.2f GiB of %s (%.1f GiB) in %.2f s: %.0f MB/s" % (
        total / 2**30, os.path.basename(target), size / 2**30, seconds, total / 1e6 / seconds))


if __name__ == "__main__":
    main()
