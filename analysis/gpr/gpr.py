

import math

import torch

# from smoothest to roughest
KERNELS = ("rbf", "matern52", "matern32")
MIN_NOISE = 1e-6


def fit_scaler(X):
    means = X.mean(dim=0)
    sds = X.std(dim=0, correction=0)
    sds = torch.where(sds == 0, torch.ones_like(sds), sds)
    return (means, sds)


def apply_scaler(X, means, sds):
    return (X - means) / sds


def squared_distances(A, B, length_scales):
    A = A / length_scales
    B = B / length_scales
    sq = (A * A).sum(dim=1).reshape(-1, 1) + (B * B).sum(dim=1).reshape(1, -1) - 2 * A @ B.T
    return sq.clamp_min(0.0)



def kernel(sq, signal, kind):
    if kind == "rbf":
        return signal * torch.exp(-0.5 * sq)
    # the gradient of sqrt is infinite at 0, so take the root only where the distance is above 0
    positive = sq > 0
    r = torch.where(positive, torch.sqrt(torch.where(positive, sq, torch.ones_like(sq))),
                    torch.zeros_like(sq))
    if kind == "matern32":
        a = math.sqrt(3) * r
        return signal * (1 + a) * torch.exp(-a)
    if kind == "matern52":
        a = math.sqrt(5) * r
        return signal * (1 + a + a * a / 3) * torch.exp(-a)
    raise ValueError(f"kernel is {kind!r}, but it must be one of {', '.join(KERNELS)}")


def unpack(log_params):
    length_scales = torch.exp(log_params[:-2])
    signal = torch.exp(log_params[-2])
    noise = torch.exp(log_params[-1]) + MIN_NOISE
    return length_scales, signal, noise



def negative_log_likelihood(log_params, X, y, kind):
    length_scales, signal, noise = unpack(log_params)
    K = kernel(squared_distances(X, X, length_scales), signal, kind)
    K = K + noise * torch.eye(X.shape[0], dtype=X.dtype)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y.reshape(-1, 1), L)
    fit = 0.5 * (y.reshape(1, -1) @ alpha).squeeze()
    complexity = torch.log(torch.diagonal(L)).sum()
    return fit + complexity + 0.5 * X.shape[0] * math.log(2 * math.pi)



def fit_hyperparameters(X, y, kind, ard, steps):
    d = X.shape[1] if ard else 1
    log_params = torch.zeros(d + 2, dtype=X.dtype)
    log_params[-1] = math.log(0.1)
    log_params.requires_grad_(True)
    optimizer = torch.optim.LBFGS([log_params], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = negative_log_likelihood(log_params, X, y, kind)
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_params.detach()


def train_gpr(rows, targets, kind="matern52", ard=True, steps=200):
    if kind not in KERNELS:
        raise ValueError(f"kernel is {kind!r}, but it must be one of {', '.join(KERNELS)}")
    torch.set_num_threads(1)
    X = torch.tensor(rows, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64).reshape(-1, 1)
    x_means, x_sds = fit_scaler(X)
    y_means, y_sds = fit_scaler(y)
    X_scaled = apply_scaler(X, x_means, x_sds)
    y_scaled = apply_scaler(y, y_means, y_sds).reshape(-1)
    log_params = fit_hyperparameters(X_scaled, y_scaled, kind, ard, steps)

    length_scales, signal, noise = unpack(log_params)
    K = kernel(squared_distances(X_scaled, X_scaled, length_scales), signal, kind)
    L = torch.linalg.cholesky(K + noise * torch.eye(X.shape[0], dtype=X.dtype))
    alpha = torch.cholesky_solve(y_scaled.reshape(-1, 1), L)
    return {"kind": kind, "X": X_scaled, "L": L, "alpha": alpha, "log_params": log_params,
            "x_means": x_means, "x_sds": x_sds, "y_means": y_means, "y_sds": y_sds}



def predict(model, rows, return_std=False):
    X = apply_scaler(torch.tensor(rows, dtype=torch.float64), model["x_means"], model["x_sds"])
    length_scales, signal, noise = unpack(model["log_params"])
    K_star = kernel(squared_distances(model["X"], X, length_scales), signal, model["kind"])
    mean = (K_star.T @ model["alpha"]).reshape(-1)
    mean = mean * model["y_sds"] + model["y_means"]
    if not return_std:
        return mean.tolist()
    v = torch.linalg.solve_triangular(model["L"], K_star, upper=False)
    var = (signal - (v * v).sum(dim=0) + noise).clamp_min(0.0)
    std = torch.sqrt(var) * model["y_sds"]
    return mean.tolist(), std.tolist()


# What the model learned
# - length scales: in standard deviations of each (logged) setting
# - signal_sd and noise_sd: in the units of the target, so with a logged target a noise_sd of
#   0.2 means runs with the same settings typically land about 20% apart from what the settings
#   predict
def learned_settings(model, features):
    length_scales, signal, noise = unpack(model["log_params"])
    scales = length_scales.tolist()
    if len(scales) == 1:
        scales = scales * len(features)
    y_sd = model["y_sds"].item()
    return {"length_scales": dict(zip(features, scales)), "signal_sd": math.sqrt(signal.item()) * y_sd,
            "noise_sd": math.sqrt(noise.item()) * y_sd}
