"""Shared pieces of the benchmarks' --occupancy experiments, which time the generated
kernels (and any baseline with its own launch configuration) at both the default and
the CUDA occupancy-guided launch configuration.

A benchmark keeps, per matrix, (index, name, nnz, rows), where rows maps a key to one
measurement: {"latency_ms": ..., "correct": ...}. The key is an implementation key,
e.g. ("nacho",) or ("nacho", "dense_y"), followed by the launch mode ("standard" or
"occupancy").
"""

import csv

import config


def add_occupancy_argument(parser, who, outputs):
    """The --occupancy flag; who is what it also runs (e.g. "nacho and LBS"), outputs
    the files it adds."""
    parser.add_argument(
        "--occupancy", action="store_true",
        help=f"also run {who} at the occupancy-guided launch configurations, with "
             f"results in {outputs}")


def occupancy_speedups(matrices, key):
    """(speedups, correct) of one implementation, one entry per matrix: its default
    latency over its occupancy latency, both from that matrix's own rows (None if either
    is missing), and whether both of those results were correct."""
    speedups, correct = [], []
    for _, _, _, rows in matrices:
        default = rows[(*key, "standard")]
        occupancy = rows[(*key, "occupancy")]
        if default["latency_ms"] is None or occupancy["latency_ms"] is None:
            speedups.append(None)
        else:
            speedups.append(default["latency_ms"] / occupancy["latency_ms"])
        correct.append(bool(default["correct"] and occupancy["correct"]))
    return speedups, correct


class OccupancyCSV:
    """The occupancy experiment's CSV, one row per matrix, implementation and launch
    mode. Rows are written as each matrix finishes, so a sweep cut short keeps what it
    ran. With save False, nothing is written."""

    def __init__(self, filename, fields, save=True):
        self.file = self.writer = None
        if save:
            config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            path = config.RESULTS_DIR / filename
            self.file = open(path, "w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=fields)
            self.writer.writeheader()
            print(f"Writing: {path}")

    def write(self, index, name, nnz, rows):
        if self.writer is None:
            return
        for row in rows:
            self.writer.writerow({"index": index, "matrix": name, "nnz": nnz, **row})
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
