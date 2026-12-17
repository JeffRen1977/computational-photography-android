"""Small explicit linear operators; no external dependencies or hidden targets."""
import argparse
import cmath
import csv
import json
import math
import random
from pathlib import Path


def validate_contract(contract):
    for key in ("width", "height", "row_stride", "pixel_stride", "bit_depth"):
        if type(contract.get(key)) is not int or contract[key] <= 0:
            raise ValueError(f"{key}: expected a positive integer")
    if contract["row_stride"] < contract["width"] * contract["pixel_stride"]:
        raise ValueError("row_stride is shorter than a row")
    black, white = contract.get("black"), contract.get("white")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (black, white)):
        raise ValueError("levels must be finite numbers")
    if not 0 <= black < white <= 2 ** contract["bit_depth"] - 1:
        raise ValueError("invalid black/white range")
    if contract.get("cfa") not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        raise ValueError("unknown CFA")
    if contract.get("domain") != "raw_dn":
        raise ValueError("expected RAW code-value domain")
    return True


def crop_phase(cfa, x, y):
    return "".join(cfa[((row + y) % 2) * 2 + (col + x) % 2] for row in range(2) for col in range(2))


def convolve(values, kernel):
    """Circular convolution; odd centered kernel, explicit periodic boundary."""
    if not values or not kernel or len(kernel) % 2 != 1:
        raise ValueError("nonempty signal and odd kernel required")
    radius = len(kernel) // 2
    return [sum(k * values[(i - (j - radius)) % len(values)] for j, k in enumerate(kernel)) for i in range(len(values))]


def forward(values, kernel, stride=1):
    if type(stride) is not int or stride <= 0:
        raise ValueError("positive integer stride required")
    return convolve(values, kernel)[::stride]


def matrix(kernel, size, stride=1):
    columns = [forward([float(i == j) for i in range(size)], kernel, stride) for j in range(size)]
    return [list(row) for row in zip(*columns)]


def matvec(a, x):
    return [sum(v * w for v, w in zip(row, x)) for row in a]


def transpose(a):
    return [list(row) for row in zip(*a)]


def solve(a, b):
    n = len(b)
    rows = [list(row) + [value] for row, value in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("singular system; regularize or change observations")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [value / scale for value in rows[col]]
        for row in range(n):
            if row != col:
                factor = rows[row][col]
                rows[row] = [x - factor * y for x, y in zip(rows[row], rows[col])]
    return [row[-1] for row in rows]


def reconstruct(a, y, regularization):
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("positive finite regularization required")
    at = transpose(a)
    gram = [[sum(v * w for v, w in zip(row, col)) + (regularization if i == j else 0)
             for j, col in enumerate(at)] for i, row in enumerate(at)]
    return solve(gram, matvec(at, y))


def dft(values):
    n = len(values)
    return [sum(v * cmath.exp(-2j * math.pi * k * i / n) for i, v in enumerate(values)) for k in range(n)]


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    n = 32
    target = [0.4 + 0.2 * math.sin(2 * math.pi * i / n) + 0.08 * (-1) ** i for i in range(n)]
    kernel = [0.25, 0.5, 0.25]
    a = matrix(kernel, n, 2)
    rng = random.Random(204)
    observed = [v + rng.gauss(0, .01) for v in matvec(a, target)]
    rows = []
    estimates = {}
    for lam in (.0001, .001, .01, .1, 1.0):
        estimate = reconstruct(a, observed, lam)
        estimates[str(lam)] = estimate
        rows.append({"lambda": lam, "mse": sum((x-y)**2 for x,y in zip(estimate,target))/n,
                     "residual": sum((x-y)**2 for x,y in zip(matvec(a,estimate),observed))/len(observed),
                     "norm_squared": sum(x*x for x in estimate)})
    with (output / "metrics.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output / "inputs.json").write_text(json.dumps({"observed": observed, "kernel": kernel, "size": n, "stride": 2, "boundary": "periodic", "seed": 204}, indent=2)+'\n')
    (output / "reference.json").write_text(json.dumps({"synthetic_target_for_scoring_only": target, "estimates": estimates}, indent=2)+'\n')
    print(f"Foundations: {len(rows)} reconstruction cases; {len(observed)} observations for {n} unknowns; {output}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
