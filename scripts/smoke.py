"""Run the built frontend against disposable test data on localhost."""
import os
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time

import numpy as np
import uvicorn
from backend.experiments import runner as research
from backend.app import app
from tests.test_pipeline import R, y
from scripts.research import execute


def main():
    with TemporaryDirectory() as folder:
        research.ROOT = Path(folder)
        # Scale the disposable fixture to the input units for browser interaction tests.
        rows = np.round(R * [1, 15, 8, 4, 18, 3, .08, 5] + [0, 30, 30, 4, 0, 14, 0, 20], 3)
        rows[:, [0, 7]] = np.rint(rows[:, [0, 7]])
        for j in range(1, 6):
            rows[::(j+3)*2, j] = 0
        research.load_data = lambda: (rows, y)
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
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        worker = Thread(target=server.run, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("Could not start fixture server")
            port = server.servers[0].sockets[0].getsockname()[1]
            def browser(mode):
                subprocess.run(["node", "smoke.mjs"], check=True,
                               cwd=Path(__file__).resolve().parents[1] / "frontend",
                               env=dict(os.environ, CURVANCE_FIXTURE=mode, CURVANCE_TEST_PORT=str(port)))

            browser("loaded")
            path = research.ROOT / "E08.json"
            data = research.read("E08")
            data["code"] = "outdated-fixture"
            path.write_text(json.dumps(data),encoding="utf8")
            browser("stale")
            path.rename(research.ROOT / "E08.saved")
            browser("missing")
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
