import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import warnings

warnings.filterwarnings('ignore')

# ==================== Multifractal computation function ====================
def compute_multifractal_spectrum(mask_3d, box_sizes=None, q_range=None):
    if box_sizes is None:
        box_sizes = [2, 4, 8, 16, 32]
    if q_range is None:
        q_range = np.linspace(-5, 5, 41)

    L = mask_3d.shape[0]
    box_sizes = [r for r in box_sizes if r <= L]
    if len(box_sizes) < 3:
        return None

    total_mass = np.sum(mask_3d)
    if total_mass == 0:
        return None

    n_q = len(q_range)
    Zq_matrix = np.zeros((len(box_sizes), n_q))
    for i_r, r in enumerate(box_sizes):
        probs = []
        for x in range(0, L, r):
            for y in range(0, L, r):
                for z in range(0, L, r):
                    block = mask_3d[x:min(x + r, L),
                                    y:min(y + r, L),
                                    z:min(z + r, L)]
                    mass = np.sum(block)
                    if mass > 0:
                        probs.append(mass / total_mass)
        if len(probs) == 0:
            continue
        probs = np.array(probs)
        for i_q, q in enumerate(q_range):
            if q == 1.0:
                Zq_matrix[i_r, i_q] = 1.0
            else:
                Zq_matrix[i_r, i_q] = np.sum(probs ** q)

    log_r = np.log(np.array(box_sizes, dtype=float))
    tau = np.zeros(n_q)
    valid_fits = 0
    for i_q, q in enumerate(q_range):
        if q == 1.0:
            tau[i_q] = 0.0
            valid_fits += 1
            continue
        log_Zq = np.log(Zq_matrix[:, i_q] + 1e-15)
        valid = (Zq_matrix[:, i_q] > 0) & (~np.isinf(log_Zq))
        if np.sum(valid) < 3:
            tau[i_q] = np.nan
            continue
        coeff = np.polyfit(log_r[valid], log_Zq[valid], 1)
        tau[i_q] = coeff[0]
        valid_fits += 1

    if valid_fits < 3:
        return None

    dq = q_range[1] - q_range[0]
    valid_tau = ~np.isnan(tau)
    alpha_all = np.full(n_q, np.nan)
    if np.sum(valid_tau) >= 5:
        alpha_valid_ = np.gradient(tau[valid_tau], dq, edge_order=2)
        alpha_all[valid_tau] = alpha_valid_
    idx_q1 = np.argmin(np.abs(q_range - 1.0))
    D1 = alpha_all[idx_q1] if not np.isnan(alpha_all[idx_q1]) else np.nan

    Dq = np.zeros(n_q)
    for i_q, q in enumerate(q_range):
        if q == 1.0:
            Dq[i_q] = D1
        else:
            Dq[i_q] = tau[i_q] / (q - 1)

    alpha = alpha_all
    f_alpha = q_range * alpha - tau
    valid_f = (f_alpha >= -1e-6) & (~np.isnan(alpha))
    if np.sum(valid_f) > 0:
        Delta_alpha = np.max(alpha[valid_f]) - np.min(alpha[valid_f])
    else:
        Delta_alpha = np.nan

    return {
        'q_range': q_range,
        'tau': tau,
        'Dq': Dq,
        'alpha': alpha,
        'f_alpha': f_alpha,
        'D1': D1,
        'Delta_alpha': Delta_alpha
    }


# ==================== Load data ====================
label_file = 'domain_labels_3d.npy'
if not os.path.exists(label_file):
    raise FileNotFoundError(f"File not found: {label_file}")

labels = np.load(label_file)
domain_ids, counts = np.unique(labels[labels > 0], return_counts=True)
if len(domain_ids) == 0:
    raise ValueError("No domain exists")
largest_id = domain_ids[np.argmax(counts)]
mask = (labels == largest_id).astype(np.int8)
L = mask.shape[0]

# Multifractal spectrum (using 7 box sizes)
mf_box_sizes = [2, 4, 8, 16, 32]
mf = compute_multifractal_spectrum(
    mask,
    box_sizes=mf_box_sizes,
    q_range=np.linspace(-5, 5, 41)
)
if mf is None:
    raise RuntimeError("Multifractal computation failed")

alpha = mf['alpha']
f_alpha = mf['f_alpha']
valid = (f_alpha >= -1e-6) & (~np.isnan(alpha))
alpha_valid = alpha[valid]
f_valid = f_alpha[valid]
Delta_alpha = mf['Delta_alpha']

# Minimum/maximum alpha points
idx_min = np.argmin(alpha_valid)
idx_max = np.argmax(alpha_valid)
alpha_min_val = alpha_valid[idx_min]
alpha_max_val = alpha_valid[idx_max]
f_at_min = f_valid[idx_min]
f_at_max = f_valid[idx_max]

# ---------- Thin out data points ----------
sort_idx = np.argsort(alpha_valid)
alpha_sorted = alpha_valid[sort_idx]
f_sorted = f_valid[sort_idx]

threshold = 0.05
selected_idx = [0]
last_alpha = alpha_sorted[0]
for i in range(1, len(alpha_sorted)):
    if alpha_sorted[i] - last_alpha >= threshold:
        selected_idx.append(i)
        last_alpha = alpha_sorted[i]

sorted_idx_min = np.where(alpha_sorted == alpha_min_val)[0][0]
sorted_idx_max = np.where(alpha_sorted == alpha_max_val)[0][0]
if sorted_idx_min not in selected_idx:
    selected_idx.append(sorted_idx_min)
if sorted_idx_max not in selected_idx:
    selected_idx.append(sorted_idx_max)
selected_idx = sorted(set(selected_idx))

alpha_sparse = alpha_sorted[selected_idx]
f_sparse = f_sorted[selected_idx]

# ==================== Compute N(ε) from mask on the fly (for main plot) ====================
ll_box_sizes = np.array([2, 4, 8, 16, 32])
ll_box_sizes = ll_box_sizes[ll_box_sizes <= L]          # drop sizes larger than L

N_eps = []
for r in ll_box_sizes:
    count = 0
    for x in range(0, L, r):
        for y in range(0, L, r):
            for z in range(0, L, r):
                block = mask[x:min(x + r, L),
                             y:min(y + r, L),
                             z:min(z + r, L)]
                if np.sum(block) > 0:
                    count += 1
    N_eps.append(count)
N_eps = np.array(N_eps, dtype=float)

log_sizes = np.log(ll_box_sizes.astype(float))
log_counts = np.log(N_eps)

# ---------- Linear fit D0 = -slope (with slope standard error) ----------
# Use polyfit(cov=True) to get the slope and its standard deviation directly
coeff, cov = np.polyfit(log_sizes, log_counts, 1, cov=True)
slope = coeff[0]
intercept = coeff[1]
slope_err = np.sqrt(cov[0, 0])          # <- standard error of the slope

fractal_dim = -slope                     # D0
fractal_dim_err = slope_err              # fit error of D0 (negation does not change the absolute value)

# ---------- Compute R² ----------
y_pred = slope * log_sizes + intercept
ss_res = np.sum((log_counts - y_pred) ** 2)
ss_tot = np.sum((log_counts - np.mean(log_counts)) ** 2)
r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

print(f"[Main] D0 = {fractal_dim:.4f} ± {fractal_dim_err:.4f}, R² = {r_squared:.4f}")
print(f"[Main] log N(ε) = {np.round(log_counts, 4)}")
print(f"[Main] log ε   = {np.round(log_sizes, 4)}")


# ==================== Set plot style ====================
try:
    plt.style.use('nature.mplstyle')
    print("Using nature.mplstyle style")
except Exception:
    print("Warning: nature.mplstyle not found, using default style")
    mpl.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8,
        'figure.titlesize': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'figure.figsize': (2.5, 2),
        'lines.linewidth': 1,
        'lines.markersize': 4,
        'axes.linewidth': 0.5,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'grid.linewidth': 0.3
    })


# ==================== Main plot: log-log fit ====================
fig, ax = plt.subplots(figsize=(3.5, 2.5))

ax.scatter(log_sizes, log_counts, s=80, color='black',
           linewidth=0.5, zorder=3, alpha=0.8)

x_fit = np.array([log_sizes.min(), log_sizes.max()])
y_fit = slope * x_fit + intercept
ax.plot(x_fit, y_fit, '--', linewidth=1.5, alpha=1.0, color='grey')

# Annotate D0 (with error) and R² on the plot
dim_text = (f'$D_0 = {fractal_dim:.3f} \\pm {fractal_dim_err:.3f}$\n'
            f'$R^2 = {r_squared:.3f}$')
ax.text(0.95, 0.95, dim_text, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right')

ax.set_xlabel(r'$\log(\epsilon)$', fontsize=12, labelpad=2)
ax.set_ylabel(r'$\log N(\epsilon)$', fontsize=12, labelpad=2)

# Set axis limits automatically (5% margin)
x_margin = 0.05 * (log_sizes.max() - log_sizes.min())
y_margin = 0.05 * (log_counts.max() - log_counts.min())
ax.set_xlim(log_sizes.min() - x_margin, log_sizes.max() + x_margin)
ax.set_ylim(log_counts.min() - y_margin, log_counts.max() + y_margin)
ax.tick_params(axis='both', which='major', labelsize=11, length=4, width=1.2)

# ==================== Inset f(α) panel ====================
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

inset_ax = inset_axes(ax, width="35%", height="35%",
                      bbox_to_anchor=(0.115, 0.14, 1, 1),
                      bbox_transform=ax.transAxes,
                      loc='lower left',
                      borderpad=0)

inset_ax.plot(alpha_valid, f_valid, '-', color='black', linewidth=1.0)
inset_ax.plot(alpha_sparse, f_sparse, 'o', color='black',
              markersize=5, markerfacecolor='black', markeredgewidth=0,
              alpha=0.7)

inset_ax.set_title("Multifractal spectrum", fontsize=7.5)

# ---- x axis fixed to [2.4, 4.1], y axis fixed to [1.25, 3.1] ----
X_MIN = 2.4
X_MAX = 4.1
Y_MIN = 1.25
Y_MAX = 3.10

inset_ax.set_xlim(X_MIN, X_MAX)
inset_ax.set_ylim(Y_MIN, Y_MAX)

# ---- x ticks fixed to 2.5, 3.0, 3.5, 4.0 ----
inset_ax.set_xticks([2.5, 3.0, 3.5, 4.0])
inset_ax.set_xticklabels(['2.5', '3.0', '3.5', '4.0'])

# ---- y ticks fixed to 1.5, 2, 2.5, 3.0 ----
inset_ax.set_yticks([1.5, 2.0, 2.5, 3.0])
inset_ax.set_yticklabels(['1.5', '2.0', '2.5', '3.0'])

inset_ax.set_xlabel(r'$\alpha$', fontsize=8, labelpad=1)
inset_ax.set_ylabel(r'$f(\alpha)$', fontsize=8, labelpad=1)
inset_ax.tick_params(axis='both', labelsize=7, length=2.5, width=0.8)

# Δα annotation (positioned relative to the bottom of the view to avoid overflow)
y_range = Y_MAX - Y_MIN
y_arrow = Y_MIN + 0.08 * y_range
inset_ax.annotate('', xy=(alpha_min_val, y_arrow), xytext=(alpha_max_val, y_arrow),
                  arrowprops=dict(arrowstyle='<->', color='black', lw=0.8),
                  clip_on=False)
inset_ax.text((alpha_min_val + alpha_max_val) / 2,
              y_arrow + 0.15 * y_range,
              rf'$\Delta\alpha$ = {Delta_alpha:.3f}',
              ha='center', va='top', fontsize=6, color='black')

# Vertical dashed lines (from the f value down to the lower y limit)
inset_ax.plot([alpha_min_val, alpha_min_val], [f_at_min, Y_MIN],
              color='gray', linestyle='--', linewidth=0.5)
inset_ax.plot([alpha_max_val, alpha_max_val], [f_at_max, Y_MIN],
              color='gray', linestyle='--', linewidth=0.5)

plt.tight_layout()

output_path = "combined_loglog_falpha.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Figure saved: {output_path}")

plt.show()
