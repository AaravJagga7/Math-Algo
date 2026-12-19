"""Run the built frontend against disposable test data on localhost."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time

import uvicorn
from backend.experiments import runner as research
from backend.app import app
from tests.test_pipeline import R, y
from scripts.research import execute


def main():
    with TemporaryDirectory() as folder:
        research.ROOT = Path(folder)
        research.load_data = lambda: (R, y)
        research.HASH = "browser-test-only"
        # Keep all fixture sizes small while preserving distinct chart coordinates.
        generator, solver = research.synthetic, research.solve
        def tiny(n, d, *args, **kwargs):
            return generator(32+n//100, 2+int(d).bit_length(), *args, **kwargs)

        def bounded(obj, method, **kwargs):
            kwargs.setdefault("cap", 80)
            return solver(obj, method, **kwargs)

        research.synthetic, research.solve = tiny, bounded
        execute("all", 1, resume=True)
        execute("all", 1, resume=True)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="error"))
        worker = Thread(target=server.run, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("Could not start fixture server on port 8765")
            subprocess.run(["node", "smoke.mjs"], check=True,
                           cwd=Path(__file__).resolve().parents[1] / "frontend",
                           env=dict(os.environ, CURVANCE_FIXTURE="1"))
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
