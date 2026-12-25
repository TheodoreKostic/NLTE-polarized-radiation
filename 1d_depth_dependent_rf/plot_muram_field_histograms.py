"""Compare magnetic-field distributions in two MURaM iso-tau slices.

The assumed variable order matches the local MURaM reader: rho, vx, vy,
vz, internal energy, Bx, By, Bz, followed by any optional variables.
MURaM x is vertical; the transverse reference is +y towards +z.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_magnetic_slice(path):
    """Read the three magnetic planes in gauss and the slice metadata."""
    path = Path(path)
    with path.open("rb") as stream:
        header = np.fromfile(stream, dtype="<f4", count=4)
    if len(header) != 4 or not np.isfinite(header).all():
        raise ValueError(f"{path}: missing or invalid float32 header")
    values = header[:3]
    if np.any(values != np.floor(values)) or np.any(values <= 0):
        raise ValueError(f"{path}: invalid variable count or dimensions")
    nvar, nx, ny = (int(value) for value in values)
    if nvar < 8:
        raise ValueError(f"{path}: at least eight variables are needed for Bx, By and Bz")
    expected = 16 + 4 * nvar * nx * ny
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: expected {expected} bytes from header, found {actual}")
    data = np.memmap(path, dtype="<f4", mode="r", offset=16, shape=(nvar, ny, nx))
    field = np.asarray(data[5:8], dtype=np.float64) * np.sqrt(4 * np.pi)
    if not np.isfinite(field).all():
        raise ValueError(f"{path}: magnetic field contains non-finite values")
    return field, (nx, ny), float(header[3])


def field_distributions(field):
    """Return magnitude, vertical component, inclination and azimuth."""
    vertical, horizontal_x, horizontal_y = field
    horizontal = np.hypot(horizontal_x, horizontal_y)
    strength = np.hypot(vertical, horizontal)
    inclination = np.degrees(np.arctan2(horizontal[strength > 0], vertical[strength > 0]))
    azimuth = np.degrees(np.arctan2(horizontal_y[horizontal > 0], horizontal_x[horizontal > 0]))
    return strength.ravel(), vertical.ravel(), inclination, azimuth


def field_summary(field):
    strength, vertical, inclination, azimuth = field_distributions(field)
    return {
        "pixels": int(strength.size),
        "zero_field_pixels": int(np.count_nonzero(strength == 0)),
        "zero_horizontal_pixels": int(strength.size - azimuth.size),
        "strength_mean_G": float(np.mean(strength)),
        "strength_quantiles_G": {
            str(p): float(v) for p, v in zip((10, 50, 90, 99),
                                             np.percentile(strength, (10, 50, 90, 99)))
        },
        "vertical_mean_G": float(np.mean(vertical)),
        "inclination_samples": int(inclination.size),
        "azimuth_samples": int(azimuth.size),
    }


def plot_histograms(slices, output):
    distributions = [field_distributions(item["field"]) for item in slices]
    positive = [values[0][values[0] > 0] for values in distributions]
    if any(not len(values) for values in positive):
        raise ValueError("each slice must contain at least one nonzero field")
    low = np.floor(np.log10(min(values.min() for values in positive)))
    high = np.ceil(np.log10(max(values.max() for values in positive)))
    if low == high:
        high += 1
    max_vertical = max(np.max(np.abs(values[1])) for values in distributions)
    if max_vertical == 0:
        max_vertical = 1.
    edges = (
        np.logspace(low, high, 101),
        np.linspace(-max_vertical, max_vertical, 161),
        np.linspace(0, 180, 91),
        np.linspace(-180, 180, 91),
    )
    labels = (
        r"Field strength $|B|$ [G]",
        r"Vertical field $B_x$ [G]",
        r"Inclination from $+x$ [degrees]",
        r"Azimuth from $+y$ toward $+z$ [degrees]",
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for axis, index in zip(axes.flat, range(4)):
        for item, values, nonzero in zip(slices, distributions, positive):
            samples = nonzero if index == 0 else values[index]
            if not len(samples):
                raise ValueError(f"{item['label']}: no defined samples for {labels[index]}")
            counts, _ = np.histogram(samples, bins=edges[index])
            if counts.sum() != len(samples):
                raise ValueError(f"{item['label']}: histogram omitted samples for {labels[index]}")
            axis.stairs(100 * counts / len(samples), edges[index], label=item["label"])
        axis.set_xlabel(labels[index])
        axis.set_ylabel("Pixels [% per bin]")
        axis.grid(alpha=0.25)
        axis.legend()
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("Nonzero field; logarithmic bins")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Signed component; logarithmic count scale")
    axes[1, 0].set_title("Undefined for zero field")
    axes[1, 1].set_title("Undefined for zero transverse field")
    fig.suptitle("MURaM magnetic-field distributions at iso-tau surfaces")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-one", required=True, type=Path, help="slice at tau=1")
    parser.add_argument("--tau-tenth", required=True, type=Path, help="slice at tau=0.1")
    parser.add_argument("--outdir", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    slices = []
    for path, label in ((args.tau_one, "log tau = 0"), (args.tau_tenth, "log tau = -1")):
        field, shape, time = read_magnetic_slice(path)
        slices.append({"path": path, "label": label, "field": field, "shape": shape, "time": time})
    if slices[0]["shape"] != slices[1]["shape"] or slices[0]["time"] != slices[1]["time"]:
        raise ValueError("slices must have the same dimensions and simulation time")
    args.outdir.mkdir(parents=True, exist_ok=False)
    plot_histograms(slices, args.outdir / "magnetic_field_histograms.png")
    summary = {
        "convention": "MURaM x vertical; inclination from +x; azimuth +y toward +z",
        "scaling": "stored field multiplied by sqrt(4*pi) to obtain gauss",
        "slices": [
            {"label": item["label"], "file": str(item["path"].resolve()),
             "shape": item["shape"], "time_s": item["time"], **field_summary(item["field"])}
            for item in slices
        ],
    }
    with (args.outdir / "magnetic_field_summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved histograms and summary in {args.outdir}")


if __name__ == "__main__":
    main()
