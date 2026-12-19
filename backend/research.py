"""Compatibility entry point for python -m backend.research."""
from backend.experiments.runner import IDS, METHODS, ROOT, SEED, benchmark, generate, read, run, synthetic

if __name__ == "__main__":
    from scripts.research import main
    main()
