# Lorenz-63 Parameter Estimation

Independent research project, NYU, supervised by Dr. Sara Shamekh.

Recovering Lorenz-63 system parameters (σ, ρ, β) from trajectory observations,
motivated by atmospheric data assimilation.

## Files
- `cnn_physics_informed_training.py` — 1D CNN trained with physics-informed 
  loss using differentiable ODE rollouts (torchdiffeq, RK4)
- `gp_importance_sampling_inference.py` — Bayesian inference pipeline using 
  Gaussian Process emulators + importance sampling for full posterior 
  recovery without ODE simulation at inference time
