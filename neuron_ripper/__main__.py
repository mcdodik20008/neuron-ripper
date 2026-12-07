"""Run Neuron Ripper pruning experiments and utilities."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "joint-surgery": "experiments.joint_surgery.runner",
    "standard-benchmarks": "experiments.standard_benchmarks.runner",
    "code-benchmarks": "experiments.code_benchmarks.runner",
    "import-weights": "models.checkpoints.install",
}


def main():
    parser = argparse.ArgumentParser(prog="python -m neuron_ripper", description=__doc__)
    parser.add_argument("command", choices=COMMANDS, help="Use COMMAND --help for its options")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    entry = import_module(f"neuron_ripper.{COMMANDS[command]}").main
    original = sys.argv
    try:
        sys.argv = [f"{parser.prog} {command}", *original[2:]]
        entry()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
