"""Stop the launched worker group when the benchmark or its SSH connection ends."""

import json
import os
import selectors
import signal
import subprocess
import sys
import time


def main():
    spec = json.loads(sys.argv[1])
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    child = subprocess.Popen(
        spec["command"],
        cwd=spec["cwd"],
        env={**os.environ, **spec["env"]},
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    selector = selectors.DefaultSelector()
    selector.register(sys.stdin.fileno(), selectors.EVENT_READ)
    deadline = time.monotonic() + spec["timeout"]
    try:
        while child.poll() is None:
            if stopping or time.monotonic() >= deadline:
                return 124
            for key, _ in selector.select(timeout=0.5):
                if not os.read(key.fd, 4096):
                    return 0
        return child.returncode
    finally:
        selector.close()
        for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 2)):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            try:
                child.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                continue
        child.wait()


if __name__ == "__main__":
    sys.exit(main())
