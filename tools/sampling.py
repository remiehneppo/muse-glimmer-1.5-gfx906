"""Sampling defaults from the pinned Muse Glimmer 1.5 INT4 generation_config.json."""

import argparse

TEMPERATURE = 1.0
TOP_K = 64
TOP_P = 0.95


def add_sampling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--temp",
        type=float,
        default=TEMPERATURE,
        help="Temperature (default: %(default)s, 0 for greedy)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Top-k (default: %(default)s, 0 for full vocabulary)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P,
        help="Nucleus probability (default: %(default)s)",
    )
