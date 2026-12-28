"""Recompute Table II from per-seed data using only the standard library."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATASETS = ("RDDTS", "UAVDT-night", "DroneVehicle")
SEEDS = range(3)


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(values, signed=False):
    spec = "+.2f" if signed else ".2f"
    return f"{mean(values):{spec}} ± {stdev(values):.2f}"


def verify():
    accuracy = read("accuracy.csv")
    timing = read("timing.csv")
    table = read("table2.csv")
    scores = {(r["Detector"], r["Method"], r["Dataset"], int(r["Seed"])):
              float(r["mAP"]) for r in accuracy}
    assert len(scores) == len(accuracy) == 72
    assert len(timing) == 24 and len(table) == 12
    computed = []
    for name in ("FCOS", "ATSS", "GFL", "VFNet"):
        metrics, costs = [], []
        for method in ("Baseline", "LiDAE"):
            group = [r for r in timing if r["Detector"] == name.lower()
                     and r["Method"] == method]
            assert sorted(int(r["Seed"]) for r in group) == list(SEEDS)
            assert len({r["SHA256"] for r in group}) == 3
            assert all(int(r["Frames"]) == 200 and float(r["Seconds"]) > 0 for r in group)
            cost, = {(float(r["GFLOPs"]), float(r["Params_M"])) for r in group}
            fps = 600 / sum(float(r["Seconds"]) for r in group)
            costs.append((*cost, fps))
            cols = [[scores[name.lower(), method, d, seed] for seed in SEEDS]
                    for d in DATASETS]
            metrics.append(cols)
            cols.append([mean(row) for row in zip(*cols)])
            computed.append([name, method, *map(summarize, cols),
                             *(f"{v:.2f}" for v in costs[-1])])
        gains = [summarize([b - a for a, b in zip(base, joint)], True)
                 for base, joint in zip(*metrics)]
        computed.append([name, "Gain", *gains,
                         *(f"{b-a:+.2f}" for a, b in zip(*costs))])
    for row, expected in zip(computed, table):
        if row != list(expected.values()):
            raise ValueError((row, expected))
    print("Verified 12 rows from 72 accuracy and 24 timing records.")


if __name__ == "__main__":
    verify()
