"""Plot the fuzzy membership functions, the shift-score surfaces and the rule base.

Run:  python scripts/plot_fuzzy.py      (writes PNGs + rules.txt to outputs/fuzzy/)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.fuzzy import FuzzyController
from src.utils import paths

# draws graphs to show the fuzzy controller

def plot_memberships(c: FuzzyController, out: Path) -> None:
    variables = list(c.config.inputs.items()) + [("shift_score", c.config.output)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (name, var) in zip(axes.ravel(), variables):
        x = np.linspace(var.lower, var.upper, 801)
        for term, spec in var.terms.items():
            from src.fuzzy import MembershipFunction
            ax.plot(x, MembershipFunction(spec)(x), label=term, linewidth=2)
        ax.set_title(name)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "membership_functions.png", dpi=130)
    plt.close(fig)


def plot_surfaces(c: FuzzyController, out: Path) -> None:
    demand = np.linspace(0, 100, 61)
    rpm = np.linspace(800, 6000, 61)
    cases = [
        ("Level, load 50%, no brake", dict(load=50, grad=0, brake=0)),
        ("Uphill 8 deg, load 90%, no brake", dict(load=90, grad=8, brake=0)),
        ("Level, load 20%, brake 80%", dict(load=20, grad=0, brake=80)),
        ("Downhill -8 deg, load 10%, no brake", dict(load=10, grad=-8, brake=0)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, kw) in zip(axes.ravel(), cases):
        z = np.array([[c.evaluate(d, r, kw["load"], kw["grad"], kw["brake"], driving_mode="normal")
                       for d in demand] for r in rpm])
        im = ax.pcolormesh(demand, rpm, z, cmap="RdBu_r", vmin=-100, vmax=100, shading="auto")
        ax.contour(demand, rpm, z, levels=[c.config.downshift_below, c.config.upshift_above],
                   colors="k", linewidths=1)
        ax.set_title(title)
        ax.set_xlabel("driver demand (%)")
        ax.set_ylabel("engine RPM")
        fig.colorbar(im, ax=ax, label="shift score (Normal mode)")
    fig.suptitle("Shift score surfaces (black lines = +/-20 decision thresholds)")
    fig.tight_layout()
    fig.savefig(out / "shift_score_surfaces.png", dpi=130)
    plt.close(fig)


def main() -> None:
    out = paths.OUTPUTS_DIR / "fuzzy"
    out.mkdir(parents=True, exist_ok=True)
    c = FuzzyController()
    plot_memberships(c, out)
    plot_surfaces(c, out)
    with open(out / "rules.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(r.describe() for r in c.rules) + "\n")
    print(f"Wrote membership_functions.png, shift_score_surfaces.png, rules.txt to {out}")


if __name__ == "__main__":
    main()
