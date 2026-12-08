"""Multifractal analysis of the largest domain at each temperature.

Directory layout expected under this script's folder:

    raw_data/
        20/  knbz_reordered.npy  label_3d.npy  acf_standard/...
        40/  ...
        ...
        300/ ...

For every temperature the script loads <temp>/label_3d.npy, takes the largest
domain (largest positive label), and computes the multifractal spectrum by box
counting. Results go to multifractal_results.txt and multifractal_summary.png
in this same folder.
"""

import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Temperature sub-directories to analyse, in Kelvin.
TEMPS = [20, 40, 60, 80, 100, 110, 120, 130, 140, 150, 160, 170, 180,
         190, 200, 210, 220, 230, 240, 250, 260, 300]

# File names inside each temperature directory.
LABEL_FILENAME = "label_3d.npy"
POLAR_FILENAME = "knbz_reordered.npy"

# Box sizes shared by every calculation.
ALL_BOX_SIZES = [2, 4, 8, 16, 32]

# ---- Plot style ----
STYLE_FILE = os.path.join(BASE_DIR, "nature.mplstyle")
try:
    plt.style.use(STYLE_FILE)
    print("Using style file: %s" % STYLE_FILE)
except Exception:
    print("Warning: nature.mplstyle not found, falling back to defaults")
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.titlesize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.linewidth": 0.5,
        "lines.linewidth": 1,
        "lines.markersize": 4,
    })


def _compute_spectrum_from_masses(masses_dict, box_sizes, q_range):
    """Build the multifractal spectrum from per-box masses.

    Returns tau(q), D(q), alpha, f(alpha) plus the analytic fit error of
    tau(0) and the R^2 of that fit.
    """
    n_q = len(q_range)
    Zq_matrix = np.zeros((len(box_sizes), n_q))

    for i_r, r in enumerate(box_sizes):
        masses = masses_dict[r]
        if len(masses) == 0:
            continue
        total = masses.sum()
        if total == 0:
            continue
        probs = masses / total
        for i_q, q in enumerate(q_range):
            if q == 1.0:
                Zq_matrix[i_r, i_q] = 1.0
            else:
                Zq_matrix[i_r, i_q] = np.sum(probs ** q)

    log_r = np.log(np.array(box_sizes, dtype=float))
    tau = np.full(n_q, np.nan)
    tau_std = np.full(n_q, np.nan)
    R2_q0 = np.nan
    valid_fits = 0

    for i_q, q in enumerate(q_range):
        if q == 1.0:
            tau[i_q] = 0.0
            tau_std[i_q] = 0.0
            valid_fits += 1
            continue
        log_Zq = np.log(Zq_matrix[:, i_q] + 1e-15)
        valid = (Zq_matrix[:, i_q] > 0) & (~np.isinf(log_Zq))
        if int(np.sum(valid)) < 3:
            continue
        x = log_r[valid]
        y = log_Zq[valid]
        # cov=True gives the standard error of the fitted slope.
        coeff, cov = np.polyfit(x, y, 1, cov=True)
        tau[i_q] = coeff[0]
        tau_std[i_q] = np.sqrt(cov[0, 0])
        valid_fits += 1
        if np.isclose(q, 0.0):
            y_pred = coeff[0] * x + coeff[1]
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            if ss_tot > 0:
                R2_q0 = 1.0 - ss_res / ss_tot

    if valid_fits < 3:
        return None

    dq = q_range[1] - q_range[0]
    valid_tau = ~np.isnan(tau)
    alpha_all = np.full(n_q, np.nan)
    if np.sum(valid_tau) >= 5:
        alpha_all[valid_tau] = np.gradient(tau[valid_tau], dq, edge_order=2)

    idx_q1 = np.argmin(np.abs(q_range - 1.0))
    D1 = alpha_all[idx_q1] if not np.isnan(alpha_all[idx_q1]) else np.nan

    Dq = np.zeros(n_q)
    for i_q, q in enumerate(q_range):
        if q == 1.0:
            Dq[i_q] = D1
        else:
            Dq[i_q] = tau[i_q] / (q - 1)

    f_alpha = q_range * alpha_all - tau
    valid_f = (f_alpha >= -1e-6) & (~np.isnan(alpha_all))
    if np.sum(valid_f) > 0:
        Delta_alpha = np.max(alpha_all[valid_f]) - np.min(alpha_all[valid_f])
    else:
        Delta_alpha = np.nan

    idx_q0 = np.argmin(np.abs(q_range))
    D0 = Dq[idx_q0]
    D0_std = tau_std[idx_q0]
    if np.isnan(D0_std):
        D0_std = 0.0
    if np.isnan(R2_q0):
        R2_q0 = 0.0

    return {
        "q_range": q_range,
        "tau": tau,
        "tau_std": tau_std,
        "Dq": Dq,
        "alpha": alpha_all,
        "f_alpha": f_alpha,
        "D0": float(D0),
        "D0_std": float(D0_std),
        "D0_R2": float(R2_q0),
        "D1": float(D1),
        "Delta_alpha": float(Delta_alpha),
    }


def compute_multifractal_spectrum(mask_3d, box_sizes=None, q_range=None,
                                  n_bootstrap=200, random_seed=42):
    """Multifractal spectrum of a binary mask, with bootstrap errors."""
    if box_sizes is None:
        box_sizes = ALL_BOX_SIZES
    if q_range is None:
        q_range = np.linspace(-5, 5, 41)

    L = mask_3d.shape[0]
    box_sizes = [r for r in box_sizes if r <= L]
    if len(box_sizes) < 3 or np.sum(mask_3d) == 0:
        return None

    masses_by_size = {}
    for r in box_sizes:
        masses = []
        for x in range(0, L, r):
            for y in range(0, L, r):
                for z in range(0, L, r):
                    block = mask_3d[x:min(x + r, L),
                                    y:min(y + r, L),
                                    z:min(z + r, L)]
                    m = np.sum(block)
                    if m > 0:
                        masses.append(m)
        masses_by_size[r] = np.array(masses, dtype=float)

    result = _compute_spectrum_from_masses(masses_by_size, box_sizes, q_range)
    if result is None:
        return None

    D1_boots, Delta_boots = [], []
    if n_bootstrap > 0:
        rng = np.random.default_rng(random_seed)
        for _ in range(n_bootstrap):
            resampled = {}
            for r in box_sizes:
                m = masses_by_size[r]
                if len(m) == 0:
                    resampled[r] = m
                else:
                    resampled[r] = rng.choice(m, size=len(m), replace=True)
            res = _compute_spectrum_from_masses(resampled, box_sizes, q_range)
            if res is None:
                continue
            if not np.isnan(res["D1"]):
                D1_boots.append(res["D1"])
            if not np.isnan(res["Delta_alpha"]):
                Delta_boots.append(res["Delta_alpha"])

    result["D1_std"] = float(np.std(D1_boots, ddof=1)) if len(D1_boots) > 1 else 0.0
    result["Delta_alpha_std"] = (
        float(np.std(Delta_boots, ddof=1)) if len(Delta_boots) > 1 else 0.0
    )
    return result


def process_temp(temp, n_bootstrap=200):
    """Multifractal analysis of the largest domain in one temperature folder."""
    label_file = os.path.join(BASE_DIR, str(temp), LABEL_FILENAME)
    if not os.path.exists(label_file):
        print("  [skip] missing file: %s" % label_file)
        return None

    try:
        labels = np.load(label_file)
    except Exception as exc:
        print("  [skip] failed to load: %s" % exc)
        return None

    domain_ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(domain_ids) == 0:
        print("  [skip] no domain present")
        return None

    largest_id = domain_ids[np.argmax(counts)]
    mask = (labels == largest_id).astype(np.int8)

    mf = compute_multifractal_spectrum(
        mask,
        box_sizes=ALL_BOX_SIZES,
        q_range=np.linspace(-5, 5, 41),
        n_bootstrap=n_bootstrap,
    )
    if mf is None:
        print("  [skip] multifractal calculation failed")
        return None

    return {
        "temp": temp,
        "D0": mf["D0"],
        "D0_std": mf["D0_std"],
        "D0_R2": mf.get("D0_R2", 0.0),
        "D1": mf["D1"],
        "D1_std": mf["D1_std"],
        "Delta_alpha": mf["Delta_alpha"],
        "Delta_alpha_std": mf["Delta_alpha_std"],
        "mf": mf,
    }


def _zero_record(temp):
    """Placeholder row used for missing data or forced zeros."""
    return {
        "temp": temp,
        "D0": 0.0, "D0_std": 0.0, "D0_R2": 0.0,
        "D1": 0.0, "D1_std": 0.0,
        "Delta_alpha": 0.0, "Delta_alpha_std": 0.0,
        "mf": None,
    }


def main():
    n_bootstrap = 200
    zero_from = 200          # temperatures at or above this are forced to zero
    row_fmt = "%6d | %10.4f | %8.4f | %9.4f | %8.4f | %10.4f"

    results = []
    for temp in sorted(TEMPS):
        if temp >= zero_from:
            print("[zero] temperature %d >= %d, forced to zero" % (temp, zero_from))
            results.append(_zero_record(temp))
            continue
        print("Processing %d/%s" % (temp, LABEL_FILENAME))
        r = process_temp(temp, n_bootstrap=n_bootstrap)
        results.append(r if r is not None else _zero_record(temp))

    if not results:
        print("\nNo temperature was processed.")
        return

    header = "Temp   |        D0 |   D0_err |        R2 |   Dalpha | Dalpha_err"
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print(header)
    print(sep)
    for r in results:
        print(row_fmt % (r["temp"], r["D0"], r["D0_std"], r["D0_R2"],
                         r["Delta_alpha"], r["Delta_alpha_std"]))
    print("=" * len(header))

    out_txt = os.path.join(BASE_DIR, "multifractal_results.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write(sep + "\n")
        for r in results:
            f.write(row_fmt % (r["temp"], r["D0"], r["D0_std"], r["D0_R2"],
                               r["Delta_alpha"], r["Delta_alpha_std"]) + "\n")
    print("\nResults saved to: %s" % out_txt)

    temps = np.array([r["temp"] for r in results], dtype=float)
    order = np.argsort(temps)
    x = temps[order]

    D0_vals = np.array([r["D0"] for r in results])[order]
    D0_errs = np.array([r["D0_std"] for r in results])[order]
    D1_vals = np.array([r["D1"] for r in results])[order]
    D1_errs = np.array([r["D1_std"] for r in results])[order]
    Delta_vals = np.array([r["Delta_alpha"] for r in results])[order]
    Delta_errs = np.array([r["Delta_alpha_std"] for r in results])[order]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    err_style = dict(capsize=3, elinewidth=0.8, capthick=0.8,
                     markersize=5, lw=1.0)

    axes[0].errorbar(x, D0_vals, yerr=D0_errs, fmt="o-",
                     color="black", **err_style)
    axes[0].set_ylabel(r"$D_0$")
    axes[0].set_title("Fractal dimension")

    axes[1].errorbar(x, D1_vals, yerr=D1_errs, fmt="^-",
                     color="tab:blue", **err_style)
    axes[1].set_ylabel(r"$D_1$")
    axes[1].set_title("Information dimension")

    axes[2].errorbar(x, Delta_vals, yerr=Delta_errs, fmt="s-",
                     color="tab:red", **err_style)
    axes[2].set_ylabel(r"$\Delta\alpha$")
    axes[2].set_title("Spectrum width")

    for ax in axes:
        ax.set_xlabel("Temperature / K")
        ax.grid(alpha=0.3, linestyle="--")

    plt.tight_layout()
    out_png = os.path.join(BASE_DIR, "multifractal_summary.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print("Summary figure saved to: %s" % out_png)
    plt.close(fig)


if __name__ == "__main__":
    main()
