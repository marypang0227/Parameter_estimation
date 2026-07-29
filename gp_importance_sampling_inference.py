"""
gp_importance_sampling_inference.py

Project: Parameter Inference in Chaotic Dynamical Systems (Lorenz-63)
Independent Research Project, New York University
Supervisor: Dr. Sara Shamekh

Overview
--------
Builds a Bayesian inference pipeline for recovering the full posterior over
Lorenz-63 parameters (sigma, rho, beta) given only a 9-dimensional vector of
trajectory moment statistics phi = (E[x], E[y], ..., E[xz]).

Nine independent Gaussian Process (GP) emulators are trained -- one per
statistic -- to map parameters -> phi, learned from a modest set of
simulated trajectories. At inference time, a large pool of parameter
samples is drawn from the prior, the trained GPs predict phi for each
sample (no ODE simulation required), and importance sampling reweights
the samples using a Gaussian likelihood against the observed phi to
approximate the true posterior. Posterior contours (67/90/99% credible
regions) are plotted per test case, along with effective sample size (ESS)
diagnostics.

This approach trades point-estimate accuracy (vs. a directly trained
regressor) for full uncertainty quantification at a fraction of the
simulation cost, since no ODE integration is needed once the GPs are fit.
"""

import numpy as np
import torch
from torch.distributions import Normal
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
 
# ----------------------------
# Prior
# ----------------------------
def get_prior():
    sigma_dist = Normal(10.0, 1.0)
    rho_dist   = Normal(28.0, 3.0)
    beta_dist  = Normal(8/3,  0.2)
    return sigma_dist, rho_dist, beta_dist
 
# ----------------------------
# Summary statistics phi
# ----------------------------
def compute_phi(traj, T_steps=2000):
    window = traj[:T_steps]              # (2000, 3)
    x, y, z = window[:,0], window[:,1], window[:,2]
    return np.array([
        x.mean(),        y.mean(),        z.mean(),
        (x**2).mean(),   (y**2).mean(),   (z**2).mean(),
        (x*y).mean(),    (y*z).mean(),    (x*z).mean()
    ])                                   # (9,)
 
# ----------------------------
# phi component names
# ----------------------------
phi_names = ['E[x]',  'E[y]',  'E[z]',
             'E[x²]', 'E[y²]', 'E[z²]',
             'E[xy]', 'E[yz]', 'E[xz]']
 
# ----------------------------
# Contour plot function
# ----------------------------
def plot_posterior_contour(thetas, weights, theta_true_j, j, eff_n,
                            save=True):
    # Resample with replacement using weights
    np.random.seed(0)
    idx       = np.random.choice(len(thetas), size=5000,
                                  p=weights, replace=True)
    resamples = thetas[idx]

    rho_samples  = resamples[:, 1]
    beta_samples = resamples[:, 2]

    # Check if samples are degenerate (all same point)
    # This happens when ESS is very low
    if np.std(rho_samples) < 1e-6 or np.std(beta_samples) < 1e-6:
    	print(f"Skipping j={j} — ESS too low")
    	return

    # KDE
    kde = gaussian_kde(np.vstack([rho_samples, beta_samples]),
                       bw_method='scott')

    # Grid
    rho_min,  rho_max  = rho_samples.min()  - 1,   rho_samples.max()  + 1
    beta_min, beta_max = beta_samples.min() - 0.1, beta_samples.max() + 0.1
    rho_grid  = np.linspace(rho_min,  rho_max,  150)
    beta_grid = np.linspace(beta_min, beta_max, 150)
    R, B      = np.meshgrid(rho_grid, beta_grid)
    Z         = kde(np.vstack([R.ravel(),
                                B.ravel()])).reshape(R.shape)

    # Check Z is valid
    if not np.isfinite(Z).all() or Z.sum() == 0:
    	print(f"  Skipping contour plot for j={j} (invalid density)")
    	return

    # Contour levels: 67%, 90%, 99%
    # z_sorted is DESCENDING → cumsum goes from peak outward
    # levels need to be ASCENDING for contourf
    z_sorted = np.sort(Z.ravel())[::-1]              # descending
    total    = z_sorted.sum()
    cumsum   = np.cumsum(z_sorted) / total           # 0 → 1
    l67 = z_sorted[np.searchsorted(cumsum, 0.67)]
    l90 = z_sorted[np.searchsorted(cumsum, 0.90)]
    l99 = z_sorted[np.searchsorted(cumsum, 0.99)]

    # Make levels strictly increasing for contourf
    # l67 > l90 > l99 (denser regions have higher values)
    # So ascending order is: l99, l90, l67, Z.max()
    levels = sorted(set([l99, l90, l67, Z.max()]))
    if len(levels) < 2:
        print(f"  Skipping contour plot for j={j} (flat density)")
        return

    # Assign colors to however many levels we have
    all_colors = ['#d3d3d3', '#888888', '#555555', '#333333']
    colors = all_colors[-(len(levels)):]

    # Posterior mean
    post_mean_j = np.average(thetas, weights=weights, axis=0)

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.contourf(R, B, Z, levels=levels, colors=colors)
    ax.contour(R, B, Z, levels=levels,
               colors=['white'], linewidths=0.5, linestyles='--')

    # True params = red star
    ax.scatter(theta_true_j[1], theta_true_j[2],
               c='red', marker='*', s=200, zorder=5)

    # Posterior mean = blue cross
    ax.scatter(post_mean_j[1], post_mean_j[2],
               c='blue', marker='+', s=150, linewidths=2, zorder=5)

    ax.set_xlabel('rho', fontsize=11)
    ax.set_ylabel('beta', fontsize=11)
    ax.set_title(
        f'Test case j={j} | '
        f'True (rho={theta_true_j[1]:.2f}, '
        f'beta={theta_true_j[2]:.2f}) | '
        f'ESS={eff_n:.0f}',
        fontsize=9
    )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(color='#333333', label='67%'),
        Patch(color='#888888', label='90%'),
        Patch(color='#d3d3d3', label='99%'),
        plt.Line2D([0],[0], marker='*', color='w',
                   markerfacecolor='red', markersize=10,
                   label='True params'),
        plt.Line2D([0],[0], marker='+', color='blue',
                   markersize=10, linewidth=2,
                   label='Post mean'),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='upper right')

    plt.tight_layout()
    if save:
        fname = f"posterior_contour_j{j}.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"  Saved: {fname}")
    plt.show()
    plt.close()
 
# ----------------------------
# Step 1: Load dataset
# ----------------------------
data = np.load(
    "dataset/lorenz63_fullstate_N500_steps2000_dt0.01"
    "_s[7,13]_r[18,42]_b[2,3.5]_seed42_20260502_204843.npz"
)
X = data["X"]   # (500, 2000, 3)
Y = data["Y"]   # (500, 3)
 
print("X shape:", X.shape)
print("Y shape:", Y.shape)
 
# ----------------------------
# Step 2: Compute phi for all 500 trajectories
# ----------------------------
Phis = np.stack([compute_phi(traj) for traj in X])  # (500, 9)
print("Phis shape:", Phis.shape)
 
# ----------------------------
# Step 3: Train/test split
# ----------------------------
np.random.seed(42)
indices   = np.random.permutation(500)
train_idx = indices[:490]
test_idx  = indices[490:]
 
Y_train   = Y[train_idx]
Phi_train = Phis[train_idx]
Y_test    = Y[test_idx]
Phi_test  = Phis[test_idx]
 
print(f"\nTraining set: {Y_train.shape}")
print(f"Test set:     {Y_test.shape}")
 
# ----------------------------
# Step 4: Scale inputs — fit ONLY on training data
# ----------------------------
scaler         = StandardScaler()
Y_train_scaled = scaler.fit_transform(Y_train)
Y_test_scaled  = scaler.transform(Y_test)
 
print("\nInput scaling done.")
print(f"  Mean: {scaler.mean_.round(3)}")
print(f"  Std:  {scaler.scale_.round(3)}")
 
# ----------------------------
# Step 5: Pick y_obs from test set
# ----------------------------
y_obs      = Phi_test[0]
theta_true = Y_test[0]
 
print(f"\ny_obs:           {y_obs.round(3)}")
print(f"True parameters: sigma={theta_true[0]:.3f}, "
      f"rho={theta_true[1]:.3f}, "
      f"beta={theta_true[2]:.3f}")
 
# ----------------------------
# Step 6: Train 9 GPs on training set
# ----------------------------
gps = []
 
for i in range(9):
    print(f"\nTraining GP {i+1}/9: {phi_names[i]}...")
 
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
              RBF(length_scale=[1.0, 1.0, 1.0],
                  length_scale_bounds=(1e-3, 100.0)) +
              WhiteKernel(noise_level=1.0,
                          noise_level_bounds=(1e-6, 10.0)))
 
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        alpha=1e-6
    )
 
    gp.fit(Y_train_scaled, Phi_train[:, i])
    gps.append(gp)
    print(f"  Learned kernel: {gp.kernel_}")
 
print("\nAll 9 GPs trained!")
 
# ----------------------------
# Step 7: Check learned noise
# ----------------------------
print("\nLearned noise levels:")
for i, gp in enumerate(gps):
    noise = gp.kernel_.k2.noise_level
    print(f"  {phi_names[i]:<10}: noise = {noise:.6f}")
 
# ----------------------------
# Step 8: Sanity check on training point
# ----------------------------
print("\n--- Sanity Check: predict on first training point ---")
y_check      = Y_train_scaled[0:1]
phi_true_chk = Phi_train[0]
 
phi_pred_mean = np.array([gp.predict(y_check)[0] for gp in gps])
phi_pred_std  = np.array([gp.predict(y_check, return_std=True)[1][0]
                           for gp in gps])
 
print(f"\n{'Component':<10} {'True':>10} {'Predicted':>10} "
      f"{'Std':>10} {'Error':>10}")
print("-" * 55)
for i in range(9):
    error = abs(phi_true_chk[i] - phi_pred_mean[i])
    print(f"{phi_names[i]:<10} "
          f"{phi_true_chk[i]:>10.3f} "
          f"{phi_pred_mean[i]:>10.3f} "
          f"{phi_pred_std[i]:>10.4f} "
          f"{error:>10.4f}")
 
# ----------------------------
# Step 9: Check GP at y_obs parameters
# ----------------------------
print("\n--- GP prediction at true parameters of y_obs ---")
theta_true_scaled = scaler.transform(theta_true.reshape(1, -1))
 
phi_at_true_mean = np.array([gp.predict(theta_true_scaled)[0]
                              for gp in gps])
phi_at_true_std  = np.array([gp.predict(theta_true_scaled,
                                         return_std=True)[1][0]
                              for gp in gps])
 
print(f"\n{'Component':<10} {'y_obs':>10} {'GP pred':>10} "
      f"{'Std':>10} {'Error':>10}")
print("-" * 55)
for i in range(9):
    error = abs(y_obs[i] - phi_at_true_mean[i])
    print(f"{phi_names[i]:<10} "
          f"{y_obs[i]:>10.3f} "
          f"{phi_at_true_mean[i]:>10.3f} "
          f"{phi_at_true_std[i]:>10.4f} "
          f"{error:>10.4f}")
 
print("\nReady for importance sampling!")
 
# ----------------------------
# Importance Sampling
# ----------------------------
Gamma_obs      = np.load("gamma_obs.npy")
gamma_obs_diag = np.diag(Gamma_obs)
print(f"\nGamma_obs loaded: {Gamma_obs.shape}")
print(f"Diagonal: {gamma_obs_diag.round(4)}")
 
def log_likelihood(y_obs, m_all, std_all, gamma_obs_diag):
    """
    y_obs:   (9,)
    m_all:   (N, 9)
    std_all: (N, 9)
    returns: (N,)
    """
    var  = std_all**2 + gamma_obs_diag
    diff = y_obs - m_all
    return (-0.5 * np.sum(np.log(var),   axis=1)
            -0.5 * np.sum(diff**2 / var, axis=1))
 
# Sample from prior
N = 50000
sigma_dist, rho_dist, beta_dist = get_prior()
sigmas = sigma_dist.sample((N,)).numpy()
rhos   = rho_dist.sample((N,)).numpy()
betas  = beta_dist.sample((N,)).numpy()
thetas = np.stack([sigmas, rhos, betas], axis=1)   # (N, 3)
 
print(f"\nSampled {N} parameter sets from prior")
print(f"thetas shape: {thetas.shape}")
 
# GP predictions for ALL thetas — done ONCE!
thetas_scaled = scaler.transform(thetas)
m_all   = np.zeros((N, 9))
std_all = np.zeros((N, 9))
 
for i, gp in enumerate(gps):
    m_all[:, i], std_all[:, i] = gp.predict(
        thetas_scaled, return_std=True
    )
print("GP predictions done.")
 
# ----------------------------
# Main loop: one test case at a time
# Print results + plot contour right after each one
# MAE printed at the very end
# ----------------------------
n_test     = len(Phi_test)
post_means = np.zeros((n_test, 3))
 
print(f"\n{'j':<5} {'True s':>8} {'True r':>8} {'True b':>8} "
      f"{'Post s':>8} {'Post r':>8} {'Post b':>8} {'Eff N':>8}")
print("-" * 70)
 
for j, y_obs_j in enumerate(Phi_test):
    theta_true_j = Y_test[j]
 
    # Compute weights
    log_likes    = log_likelihood(y_obs_j, m_all, std_all, gamma_obs_diag)
    log_weights  = log_likes - np.max(log_likes)
    weights      = np.exp(log_weights)
    weights     /= weights.sum()
 
    # Effective sample size
    eff_n = 1 / np.sum(weights**2)
 
    # Posterior mean
    post_mean      = np.average(thetas, weights=weights, axis=0)
    post_means[j]  = post_mean
 
    print(f"{j:<5} "
          f"{theta_true_j[0]:>8.3f} "
          f"{theta_true_j[1]:>8.3f} "
          f"{theta_true_j[2]:>8.3f} "
          f"{post_mean[0]:>8.3f} "
          f"{post_mean[1]:>8.3f} "
          f"{post_mean[2]:>8.3f} "
          f"{eff_n:>8.1f}")
 
    # Plot contour right after this test case
    plot_posterior_contour(
        thetas       = thetas,
        weights      = weights,
        theta_true_j = theta_true_j,
        j            = j,
        eff_n        = eff_n,
        save         = True
    )
 
# ----------------------------
# MAE at the very end
# ----------------------------
mae = np.abs(post_means - Y_test).mean(axis=0)
 
print(f"\nVal MAE (original scale) — "
      f"sigma: {mae[0]:.4f}  "
      f"rho: {mae[1]:.4f}  "
      f"beta: {mae[2]:.4f}")
