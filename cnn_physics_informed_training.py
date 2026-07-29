"""
cnn_physics_informed_training.py

Project: Parameter Inference in Chaotic Dynamical Systems (Lorenz-63)
Independent Research Project, New York University
Supervisor: Dr. Sara Shamekh

Overview
--------
Trains a 1D CNN to recover Lorenz-63 system parameters (sigma, rho, beta)
from a short observed trajectory window. Rather than only regressing
directly on the true parameters (MSE), the model can instead be trained
with a physics-informed loss: predicted parameters are plugged into a
differentiable ODE solver (torchdiffeq, RK4) to simulate forward, and the
loss compares the resulting simulated trajectory's autocorrelation
structure to the true future trajectory. This forces the network to learn
parameters that are dynamically consistent with the observed system,
rather than parameters that merely minimize point-wise error.

Supports four loss modes (--loss_function): mse, statistics (autocorrelation-
based, described above), wasserstein, and mixed.
"""

import argparse
import numpy as np
import torch
from geomloss import SamplesLoss
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint as torch_odeint

# -----------------------------
# Parse command-line arguments
# -----------------------------
parser = argparse.ArgumentParser(description='PyTorch CNN model for Lorenz parameter estimation')
parser.add_argument('--epoch',         default=300,    type=int,   help='number of training epochs')
parser.add_argument('--batch_size',    default=32,     type=int,   help='batch size for training')
parser.add_argument('--loss_function', default='statistics',  type=str,   help='loss function: mse, statistics, wasserstein or mixed')
parser.add_argument('--num_traj',      default=500,    type=int,   help='number of trajectories to use')
parser.add_argument('--blur',          default=0.05,   type=float, help='regularisation strength for wasserstein loss')
parser.add_argument('--noise_ratio',   default=0.05,   type=float, help='ratio of noise std relative to data std')
parser.add_argument('--lr',            default=1e-3,   type=float, help='learning rate')
parser.add_argument('--stats_weight',  default=1e-2,   type=float, help='weight for statistics loss in mixed mode')
args = parser.parse_args()

# -----------------------------
# Load dataset
# -----------------------------
data = np.load(
    "dataset/lorenz63_fullstate_N500_steps2000_dt0.01"
    "_s[7,13]_r[18,42]_b[2,3.5]_seed42_20260502_204843.npz"
)
X = data["X"]   # (500, 2000, 3)
Y = data["Y"]   # (500, 3)

num_traj = args.num_traj
dt       = 0.01

# ---------------------------------------------------------------
# Window layout (all indices into the full 2000-step trajectory)
#
# NOTE: Data already has spinup removed during generation.
#       Saved index 0 = physical step 1000 (on attractor).
#       No additional spinup needed here.
#
#   Input window     : traj[0:200]   → CNN sees this (T_win=200 steps)
#   Future window    : traj[200:400] → ODE simulation target
# ---------------------------------------------------------------
OBS_START  = 0
OBS_END    = 200   # exclusive; CNN input window
SIM_END    = 400   # exclusive; future window for statistics loss
T_win      = OBS_END - OBS_START   # 200 steps fed to CNN
T_sim      = SIM_END - OBS_END     # 200 steps used for statistics

traj_obs   = X[:num_traj]           # (N, 2000, 3)
theta_true = Y[:num_traj]           # (N, 3)

# CNN input: the observed window
X_sub    = traj_obs[:, OBS_START:OBS_END, :]   # (N, 200, 3)

# Future window: used only inside statistics_loss during training
X_future = traj_obs[:, OBS_END:SIM_END, :]     # (N, 200, 3)

# Initial state for ODE integration = last observed state
X_x0     = traj_obs[:, OBS_END -1, :]         # (N, 3)

print("X_sub.shape:     ", X_sub.shape)
print("X_future.shape:  ", X_future.shape)
print("theta_true.shape:", theta_true.shape)

# -----------------------------
# Noise (applied to CNN input only)
# -----------------------------
def add_gaussian_noise_seeded(x, noise_ratio, seed):
    rng   = np.random.default_rng(seed)
    scale = np.std(x, axis=(0, 1), keepdims=True)
    noise = rng.standard_normal(size=x.shape)
    return (x + noise_ratio * scale * noise).astype(np.float32)

# -----------------------------
# Train / val split
# -----------------------------
rng_np  = np.random.default_rng(0)
idx     = rng_np.permutation(num_traj)
split   = int(0.8 * num_traj)
train_idx, val_idx = idx[:split], idx[split:]

X_train,  Y_train  = X_sub[train_idx],    theta_true[train_idx]
X_val,    Y_val    = X_sub[val_idx],      theta_true[val_idx]
Xf_train, Xf_val   = X_future[train_idx], X_future[val_idx]
X0_train, X0_val   = X_x0[train_idx],     X_x0[val_idx]

noise_ratio = args.noise_ratio
X_train = add_gaussian_noise_seeded(X_train, noise_ratio, seed=0)
X_val   = add_gaussian_noise_seeded(X_val,   noise_ratio, seed=1)
# NOTE: no noise on X_future or X_x0 — used as ODE targets / initial conditions

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Normalise X (CNN inputs only)
# -----------------------------
X_mean = X_train.mean(axis=(0, 1), keepdims=True)
X_std  = X_train.std(axis=(0, 1),  keepdims=True) + 1e-8

X_train_n = (X_train - X_mean) / X_std
X_val_n   = (X_val   - X_mean) / X_std

# -----------------------------
# Normalise Y (parameter targets)
# -----------------------------
Y_mean = Y_train.mean(axis=0, keepdims=True)
Y_std  = Y_train.std(axis=0,  keepdims=True) + 1e-8

Y_train_n = (Y_train - Y_mean) / Y_std
Y_val_n   = (Y_val   - Y_mean) / Y_std

Y_mean_t = torch.tensor(Y_mean, dtype=torch.float32, device=device)
Y_std_t  = torch.tensor(Y_std,  dtype=torch.float32, device=device)

# -----------------------------
# Convert to torch tensors
# All future / x0 tensors stay in *original* scale on device.
# -----------------------------
X_train_t  = torch.tensor(X_train_n,                   dtype=torch.float32, device=device)
Y_train_t  = torch.tensor(Y_train_n,                   dtype=torch.float32, device=device)
Xf_train_t = torch.tensor(Xf_train.astype(np.float32), dtype=torch.float32, device=device)
X0_train_t = torch.tensor(X0_train.astype(np.float32), dtype=torch.float32, device=device)

X_val_t    = torch.tensor(X_val_n,                     dtype=torch.float32, device=device)
Y_val_t    = torch.tensor(Y_val_n,                     dtype=torch.float32, device=device)
Xf_val_t   = torch.tensor(Xf_val.astype(np.float32),   dtype=torch.float32, device=device)
X0_val_t   = torch.tensor(X0_val.astype(np.float32),   dtype=torch.float32, device=device)

train_dataset = TensorDataset(X_train_t, Y_train_t, X0_train_t, Xf_train_t)
val_dataset   = TensorDataset(X_val_t,   Y_val_t,   X0_val_t,  Xf_val_t)

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False)

# -----------------------------
# ODE time grid for statistics loss
# Integrate T_sim steps at dt, subsampled for speed.
# -----------------------------
subsample = 5
t_sim_np  = np.arange(0, T_sim * dt, dt * subsample, dtype=np.float64)
t_sim_t   = torch.tensor(t_sim_np, dtype=torch.float32, device=device)   # (T_sub,)
T_sub     = len(t_sim_np)

# No burn-in needed — data already starts on attractor (spinup removed in generation)
burn_sub  = 0

# -----------------------------
# Lorenz ODE
# -----------------------------
class LorenzODE(nn.Module):
    """Batched Lorenz RHS.  theta: (B, 3) = (sigma, rho, beta)."""
    def forward(self, t, state, theta):
        x, y, z          = state[:, 0], state[:, 1], state[:, 2]
        sigma, rho, beta = theta[:, 0], theta[:, 1], theta[:, 2]
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return torch.stack([dx, dy, dz], dim=1)

lorenz_func = LorenzODE().to(device)

def simulate_lorenz(theta_orig, x0_orig, t_eval):
    """
    theta_orig : (B, 3) predicted parameters in *original* scale
    x0_orig    : (B, 3) initial state in *original* scale
                 = last point of the observed window (traj[OBS_END-1])
    t_eval     : (T_sub,) integration times starting from 0
    returns    : (B, T_sub, 3)
    """
    class ODEFunc(nn.Module):
        def __init__(self, theta):
            super().__init__()
            self.theta = theta
        def forward(self, t, state):
            return lorenz_func(t, state, self.theta)

    traj = torch_odeint(ODEFunc(theta_orig), x0_orig, t_eval, method='rk4')
    return traj.permute(1, 0, 2)   # (B, T_sub, 3)

# -----------------------------
# Autocorrelation features (differentiable)
# -----------------------------
AUTOCORR_LAGS = [1, 2, 5, 10, 20]   # lags in subsampled steps

def compute_autocorr_features(x, lags=AUTOCORR_LAGS, eps=1e-6):
    """
    x    : (B, T, 3)
    lags : list of integer lags (in subsampled time steps)
    Returns (B, len(lags) * 3)

    Why autocorrelation only?
    - Captures temporal decay structure of the attractor,
      which is sensitive to (σ, ρ, β).
    - Mean/std are nearly parameter-insensitive in Lorenz 63
      and encourage collapse to a constant prediction.
    """
    features = []
    for lag in lags:
        lag = min(lag, x.shape[1] - 1)   # guard against short trajectories
        x1  = x[:, :-lag, :]             # (B, T-lag, 3)
        x2  = x[:, lag:,  :]             # (B, T-lag, 3)
        x1c = x1 - x1.mean(dim=1, keepdim=True)
        x2c = x2 - x2.mean(dim=1, keepdim=True)
        num = (x1c * x2c).mean(dim=1)                   # (B, 3)
        den = x1c.std(dim=1) * x2c.std(dim=1) + eps     # (B, 3)
        features.append(num / den)                       # (B, 3)
    return torch.cat(features, dim=1)   # (B, len(lags)*3)

# -----------------------------
# Statistics loss
# -----------------------------
def statistics_loss_fn(pred_n, x0_orig, xf_orig):
    """
    pred_n   : (B, 3)  normalised parameter predictions from CNN
    x0_orig  : (B, 3)  initial state = traj[OBS_END-1], original scale
    xf_orig  : (B, 200, 3) future window, original scale

    Steps:
    1. Denormalise predictions → (σ, ρ, β) in original scale
    2. Integrate ODE from x0 for T_sim steps → sim_traj (B, T_sub, 3)
    3. Subsample future obs to same grid     → obs_sub  (B, T_sub, 3)
    4. Compare autocorrelation features of sim vs obs
    """
    # 1. Denormalise
    theta_orig = pred_n * Y_std_t + Y_mean_t             # (B, 3)

    # 2. Simulate from last observed state
    sim_traj = simulate_lorenz(theta_orig, x0_orig, t_sim_t)   # (B, T_sub, 3)

    # 3. Subsample the real future window to the same grid
    obs_sub = xf_orig[:, ::subsample, :][:, :T_sub, :]         # (B, T_sub, 3)

    # No burn-in (burn_sub=0, data already on attractor)

    # 4. Autocorrelation comparison (normalised per feature across batch)
    ac_obs = compute_autocorr_features(obs_sub)    # (B, len(lags)*3)
    ac_sim = compute_autocorr_features(sim_traj)   # (B, len(lags)*3)

    scale = ac_obs.std(dim=0, keepdim=True) + 1e-6
    return (((ac_obs - ac_sim) / scale) ** 2).mean()

# -----------------------------
# Wasserstein loss
# -----------------------------
wasserstein_loss = SamplesLoss("sinkhorn", p=1, blur=args.blur)

def wasserstein_loss_fn(pred_n, x0_orig, xf_orig):
    """
    pred_n   : (B, 3)  normalised parameter predictions from CNN
    x0_orig  : (B, 3)  initial state = traj[OBS_END-1], original scale
    xf_orig  : (B, 200, 3) future window, original scale

    Steps:
    1. Denormalise predictions → (σ, ρ, β) in original scale
    2. Integrate ODE from x0 for T_sim steps → sim_traj (B, T_sub, 3)
    3. Subsample future obs to same grid     → obs_sub  (B, T_sub, 3)
    4. Compute Wasserstein distance between sim and obs distributions
    """
    # 1. Denormalise
    theta_orig = pred_n * Y_std_t + Y_mean_t             # (B, 3)

    # 2. Simulate from last observed state
    sim_traj = simulate_lorenz(theta_orig, x0_orig, t_sim_t)   # (B, T_sub, 3)

    # 3. Subsample the real future window to the same grid
    obs_sub = xf_orig[:, ::subsample, :][:, :T_sub, :]         # (B, T_sub, 3)

    # No burn-in (burn_sub=0, data already on attractor)

    # 4. Wasserstein distance
    if not (torch.isfinite(sim_traj).all() and torch.isfinite(obs_sub).all()):
        return torch.tensor(0.0, device=sim_traj.device, requires_grad=True)
    return wasserstein_loss(sim_traj.contiguous(), obs_sub.contiguous()).mean()

# -----------------------------
# 1D CNN Model
# -----------------------------
class NNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(3, 32,  kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)   # (B, T, 3) → (B, 3, T)
        x = self.conv(x)
        x = x.mean(dim=-1)
        return self.fc(x)

model     = NNModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
mse_loss  = nn.MSELoss()

print(model)

# -----------------------------
# Loss selector
# -----------------------------
def total_loss_fn(pred_n, Y_batch, x0_orig, xf_orig):
    if args.loss_function == 'mse':
        return mse_loss(pred_n, Y_batch)
    elif args.loss_function == 'statistics':
        return statistics_loss_fn(pred_n, x0_orig, xf_orig)
    elif args.loss_function == 'mixed':
        return (mse_loss(pred_n, Y_batch)
                + args.stats_weight * statistics_loss_fn(pred_n, x0_orig, xf_orig))
    elif args.loss_function == 'wasserstein':
        return wasserstein_loss_fn(pred_n, x0_orig, xf_orig)
    else:
        raise ValueError(f"Unknown loss_function: {args.loss_function}")

# -----------------------------
# Training loop
# -----------------------------
for epoch in range(1, args.epoch + 1):
    # ---- Train ----
    model.train()
    train_loss_sum = 0.0
    train_mae_sum  = 0.0

    for X_batch, Y_batch, X0_batch, Xf_batch in train_loader:
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = total_loss_fn(pred, Y_batch, X0_batch, Xf_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        train_loss_sum += loss.item() * len(X_batch)
        with torch.no_grad():
            train_mae_sum += (pred - Y_batch).abs().mean().item() * len(X_batch)

    train_loss = train_loss_sum / len(train_dataset)
    train_mae  = train_mae_sum  / len(train_dataset)

    # ---- Validate ----
    model.eval()
    val_loss_sum = 0.0
    val_mae_sum  = 0.0

    with torch.no_grad():
        for X_batch, Y_batch, X0_batch, Xf_batch in val_loader:
            pred = model(X_batch)
            loss = total_loss_fn(pred, Y_batch, X0_batch, Xf_batch)
            val_loss_sum += loss.item() * len(X_batch)
            val_mae_sum  += (pred - Y_batch).abs().mean().item() * len(X_batch)

    val_loss = val_loss_sum / len(val_dataset)
    val_mae  = val_mae_sum  / len(val_dataset)

    if epoch % 10 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:4d}/{args.epoch}  "
            f"train_loss={train_loss:.4f}  train_mae(norm)={train_mae:.4f}  "
            f"val_loss={val_loss:.4f}  val_mae(norm)={val_mae:.4f}"
        )

# -----------------------------
# Evaluate — back to original scale
# -----------------------------
model.eval()
with torch.no_grad():
    Y_pred_n = model(X_val_t).cpu().numpy()

Y_pred = Y_pred_n * Y_std + Y_mean

# -----------------------------
# Distribution diagnostics
# -----------------------------
try:
    from scipy.stats import wasserstein_distance
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def compute_summary_stats_np(x, eps=1e-6):
    x_t = torch.tensor(x[None, ...], dtype=torch.float32)
    with torch.no_grad():
        s = compute_autocorr_features(x_t)
    return s[0].numpy()


def corr_matrix_np(x, eps=1e-8):
    x = x - x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + eps
    x   = x / std
    return (x.T @ x) / x.shape[0]


def simulate_one_lorenz(theta, x0, T_steps, dt=0.01, subsample=1):
    t_np = np.arange(T_steps)[::subsample] * dt
    t_t  = torch.tensor(t_np, dtype=torch.float32, device=device)
    th_t = torch.tensor(theta[None, :], dtype=torch.float32, device=device)
    x0_t = torch.tensor(x0[None, :],   dtype=torch.float32, device=device)

    class _F(nn.Module):
        def __init__(self, th):
            super().__init__()
            self.theta = th
        def forward(self, t, s):
            return lorenz_func(t, s, self.theta)

    with torch.no_grad():
        traj = torch_odeint(_F(th_t), x0_t, t_t, method='rk4')
        return traj[:, 0, :].cpu().numpy()


def evaluate_diagnostics(X_val_orig, X0_val_orig, Y_pred_orig):
    summary_scores, corr_scores, wass_scores = [], [], []

    for i in range(len(X_val_orig)):
        obs   = X_val_orig[i]    # (T_sim, 3) future window
        x0    = X0_val_orig[i]   # (3,) last observed state
        theta = Y_pred_orig[i]

        sim   = simulate_one_lorenz(theta, x0, T_sim, dt=dt, subsample=subsample)
        obs_s = obs[::subsample][:T_sub]

        # No burn-in (burn_sub=0)

        if not (np.isfinite(sim).all() and np.isfinite(obs_s).all()):
            continue

        s_obs = compute_summary_stats_np(obs_s)
        s_sim = compute_summary_stats_np(sim)
        scale = np.abs(s_obs) + 1e-6
        summary_scores.append(np.sqrt(((s_obs - s_sim) / scale) ** 2).mean())

        c_obs = corr_matrix_np(obs_s)
        c_sim = corr_matrix_np(sim)
        corr_scores.append(np.linalg.norm(c_obs - c_sim, ord='fro'))

        if HAS_SCIPY:
            wass_scores.append(np.mean([
                wasserstein_distance(obs_s[:, j], sim[:, j])
                for j in range(3)
            ]))

    return {
        "summary_mismatch_mean": np.mean(summary_scores) if summary_scores else np.nan,
        "corr_mismatch_mean":    np.mean(corr_scores)    if corr_scores    else np.nan,
        "wasserstein_mean":      np.mean(wass_scores)    if wass_scores    else np.nan,
        "num_valid_samples":     len(summary_scores),
    }


diag = evaluate_diagnostics(Xf_val, X0_val, Y_pred)

print("\nAggregate diagnostics on val set:")
print(f"  Summary mismatch (mean): {diag['summary_mismatch_mean']:.6f}")
print(f"  Corr mismatch    (mean): {diag['corr_mismatch_mean']:.6f}")
if not np.isnan(diag['wasserstein_mean']):
    print(f"  Wasserstein      (mean): {diag['wasserstein_mean']:.6f}")
print(f"  Valid samples used:      {diag['num_valid_samples']}")

print("\nExample predictions (val set, original scale):")
print(f"{'':4s}  {'σ_true':>8} {'ρ_true':>8} {'β_true':>8}  "
      f"{'σ_pred':>8} {'ρ_pred':>8} {'β_pred':>8}")
for i in range(min(10, len(Y_val))):
    t_, p_ = Y_val[i], Y_pred[i]
    print(f"{i:4d}  {t_[0]:8.4f} {t_[1]:8.4f} {t_[2]:8.4f}  "
          f"{p_[0]:8.4f} {p_[1]:8.4f} {p_[2]:8.4f}")

mae = np.abs(Y_pred - Y_val).mean(axis=0)
print(f"\nVal MAE (original scale) — sigma: {mae[0]:.4f}  rho: {mae[1]:.4f}  beta: {mae[2]:.4f}")