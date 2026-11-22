import os
import sys
import threading
import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from agentic_os_harness import layout
from agentic_os_harness.graph import build

# The directories the graph is built from: every component's code, and where its toolchain reads beside it (api/db).
WATCHED = tuple(dict.fromkeys(layout.dirs("source") + tuple(
    c.under(os.path.dirname(extra)) for c in layout.components() for extra in build.extras(c))))
QUIET = 0.5  # an editor save is one event burst; a single-file dump takes 0.33 s


class Handler(FileSystemEventHandler):
    def __init__(self, root: str, on_refresh):
        self.root = root
        self.on_refresh = on_refresh
        self.pending: set[str] = set()
        self.timer: threading.Timer | None = None
        self.lock = threading.Lock()

    def on_any_event(self, event):
        for src in (getattr(event, "src_path", None), getattr(event, "dest_path", None)):
            if src and str(src).endswith(layout.suffixes()):
                self.note(os.path.relpath(src, self.root))

    def note(self, path: str):
        with self.lock:
            self.pending.add(path)
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(QUIET, self.flush)
            self.timer.start()

    def flush(self):
        with self.lock:
            changed, self.pending = sorted(self.pending), set()
        started = time.monotonic()
        graph = build.refresh(self.root, changed)
        self.on_refresh(changed, graph, time.monotonic() - started)


def watch(root: str, on_refresh=None):
    handler = Handler(root, on_refresh or (lambda changed, graph, seconds: print(
        f"refreshed {', '.join(changed)} in {seconds:.2f}s: {graph.number_of_nodes()} nodes", flush=True)))
    observer = Observer()
    for name in WATCHED:
        observer.schedule(handler, os.path.join(root, name), recursive=True)
    observer.start()
    return observer


if __name__ == "__main__":
    from agentic_os_harness import cli
    cli.load_env()
    observer = watch(layout.raw_root())
    print("watching", WATCHED, "under", layout.raw_root(), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
    sys.exit(0)
