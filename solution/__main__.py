"""Entry point: python -m solution [--inputs PATH] [--outputs PATH]"""

import argparse
from pathlib import Path

from solution.analyzer import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EX-5600 productivity analyser")
    parser.add_argument("--inputs", default="inputs", help="inputs directory")
    parser.add_argument("--outputs", default="outputs", help="outputs directory")
    args = parser.parse_args()

    run(Path(args.inputs), Path(args.outputs))
