"""Team-operated generation with immutable, resumable outputs."""
import argparse
from datetime import datetime, timezone
from backend.experiments import runner
from backend.experiments.runner import IDS, generate

ORDER = ["EDA", *IDS]


def execute(key, repeats=10, resume=False, archive=False):
    if key not in ORDER+["all"] or (resume and archive) or not 1 <= repeats <= 100:
        raise ValueError("invalid suite configuration")
    jobs = ORDER if key == "all" else [key]
    # Validate the entire resume set before generating any new files.
    if resume:
        for name in jobs:
            if (runner.ROOT / (name+".json")).exists():
                runner.check_resume(runner.read(name), repeats)
    folder = runner.ROOT / "archive" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if archive:
        targets = list(jobs)
        if "E08" in jobs and "E12" not in jobs:
            targets.append("E12")
        for name in targets:
            path = runner.ROOT / (name+".json")
            if path.exists():
                folder.mkdir(parents=True, exist_ok=True)
                path.rename(folder/path.name)
    for name in jobs:
        path = runner.ROOT / (name+".json")
        if path.exists():
            if not resume:
                raise FileExistsError(f"{name} exists. Choose --resume or --archive")
            print("Verified", name)
            continue
        print("Generating", name, flush=True)
        generate(name,repeats)
        runner.read(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=ORDER+["all"])
    parser.add_argument("--repeats", type=int, choices=range(1,101), default=10, metavar="1..100")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume",action="store_true")
    group.add_argument("--archive",action="store_true")
    execute(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
