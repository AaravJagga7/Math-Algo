import argparse
from backend.experiments.runner import IDS, generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=IDS)
    parser.add_argument("--repeats", type=int, choices=range(1, 101), default=10)
    args = parser.parse_args()
    generate(args.key, args.repeats)


if __name__ == "__main__":
    main()
