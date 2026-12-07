"""Small numerical helpers for the optimizer and the single-run demo."""

# Masking and numerical utilities adapted from the TDM codebase:
# https://github.com/hezgit/TDM/blob/main/utils.py
# JFST changes include tensor device/dtype handling and numerical safeguards.
# TDM credits MissingDataOT for related utilities; it is not imported here.
# Changes present in the October 2026 reviewer snapshot; notice added 2026-12-07.

import numpy as np
import torch
from scipy import optimize


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_mcar(X_complete, missing_rate=0.3, seed=2023):
    """Return a NaN-containing copy and a boolean mask (True means missing)."""
    X_complete = np.asarray(X_complete, dtype=np.float64)
    if X_complete.ndim != 2 or not np.isfinite(X_complete).all():
        raise ValueError('The demo requires a finite two-dimensional matrix')
    if not 0 < missing_rate < 1:
        raise ValueError('missing_rate must be between 0 and 1')
    set_seed(seed)
    mask = (torch.rand(X_complete.shape, dtype=torch.float64)
            < missing_rate).numpy()
    missing = X_complete.copy()
    missing[mask] = np.nan
    return missing, mask


def nanmean(v, *args, **kwargs):
    v = v.clone()
    is_nan = torch.isnan(v)
    v[is_nan] = 0
    numerator = v.sum(*args, **kwargs)
    denominator = (~is_nan).float().sum(*args, **kwargs).clamp_min(1.0)
    return numerator / denominator


def MAE(X, X_complete, mask):
    mask = np.asarray(mask, dtype=bool)
    return np.abs(X[mask] - X_complete[mask]).sum() / max(mask.sum(), 1)


def RMSE(X, X_complete, mask):
    mask = np.asarray(mask, dtype=bool)
    return np.sqrt(((X[mask] - X_complete[mask]) ** 2).sum()
                   / max(mask.sum(), 1))


def quantile(X, q, dim=None):
    """
    返回按 dim 的近似分位数。优先用 torch.quantile；若不可用，用 kthvalue 回退。
    q in (0,1)，dim 必须指定（否则默认按扁平向量）。
    """
    if hasattr(torch, "quantile"):
        return torch.quantile(X, q, dim=dim)

    if dim is None:
        n = X.numel()
        k = int(np.ceil(q * n))
        k = max(1, min(k, n))
        return X.view(-1).kthvalue(k).values
    else:
        n = X.size(dim)
        k = int(np.ceil(q * n))
        k = max(1, min(k, n))
        return X.kthvalue(k, dim=dim).values


def MAR_mask(X, p, p_obs):
    n, d = X.shape
    if not torch.is_tensor(X):
        X = torch.from_numpy(X)
    device, dtype = X.device, X.dtype

    mask = torch.zeros(n, d, device=device, dtype=torch.bool)
    d_obs = max(int(p_obs * d), 1)
    idxs_obs = np.random.choice(d, d_obs, replace=False)
    idxs_nas = np.array([i for i in range(d) if i not in idxs_obs])

    coeffs = pick_coeffs(X, idxs_obs, idxs_nas)
    intercepts = fit_intercepts(X[:, idxs_obs], coeffs, p)
    ps = torch.sigmoid(X[:, idxs_obs].mm(coeffs) + intercepts)
    ber = torch.rand(n, len(idxs_nas), device=device, dtype=dtype)
    mask[:, idxs_nas] = ber < ps
    return mask


def MNAR_mask_logistic(X, p, p_params=0.3, exclude_inputs=True):
    n, d = X.shape
    if not torch.is_tensor(X):
        X = torch.from_numpy(X)
    device, dtype = X.device, X.dtype

    mask = torch.zeros(n, d, device=device, dtype=torch.bool)
    if exclude_inputs:
        d_params = max(int(p_params * d), 1)
        idxs_params = np.random.choice(d, d_params, replace=False)
        idxs_nas = np.array([i for i in range(d) if i not in idxs_params])
    else:
        idxs_params = np.arange(d)
        idxs_nas = np.arange(d)

    coeffs = pick_coeffs(X, idxs_params, idxs_nas)
    intercepts = fit_intercepts(X[:, idxs_params], coeffs, p)
    ps = torch.sigmoid(X[:, idxs_params].mm(coeffs) + intercepts)
    ber = torch.rand(n, len(idxs_nas), device=device, dtype=dtype)
    mask[:, idxs_nas] = ber < ps

    if exclude_inputs:
        mask[:, idxs_params] |= (
            torch.rand(n, len(idxs_params), device=device, dtype=dtype) < p
        )
    return mask


def MNAR_mask_quantiles(X, p, q, p_params, cut="both", MCAR=False):
    n, d = X.shape
    if not torch.is_tensor(X):
        X = torch.from_numpy(X)
    device, dtype = X.device, X.dtype

    mask = torch.zeros(n, d, device=device, dtype=torch.bool)
    d_na = max(int(p_params * d), 1)
    idxs_na = np.random.choice(d, d_na, replace=False)

    if cut == "upper":
        quants = quantile(X[:, idxs_na], 1 - q, dim=0)
        m = X[:, idxs_na] >= quants
    elif cut == "lower":
        quants = quantile(X[:, idxs_na], q, dim=0)
        m = X[:, idxs_na] <= quants
    else:
        u_quants = quantile(X[:, idxs_na], 1 - q, dim=0)
        l_quants = quantile(X[:, idxs_na], q, dim=0)
        m = (X[:, idxs_na] <= l_quants) | (X[:, idxs_na] >= u_quants)

    ber = torch.rand(n, d_na, device=device, dtype=dtype)
    mask[:, idxs_na] = (ber < p) & m

    if MCAR:
        mask |= (torch.rand(n, d, device=device, dtype=dtype) < p)
    return mask


def pick_coeffs(X, idxs_obs=None, idxs_nas=None, self_mask=False):
    n, d = X.shape
    device, dtype = X.device, X.dtype

    if self_mask:
        coeffs = torch.randn(d, device=device, dtype=dtype)
        Wx = X * coeffs
        std_devs = torch.std(Wx, 0)
        std_devs[std_devs == 0] = 1.0
        coeffs /= std_devs
    else:
        d_obs = len(idxs_obs)
        d_na = len(idxs_nas)
        coeffs = torch.randn(d_obs, d_na, device=device, dtype=dtype)
        Wx = X[:, idxs_obs].mm(coeffs)
        std_devs = torch.std(Wx, 0, keepdim=True)
        std_devs[std_devs == 0] = 1.0
        coeffs /= std_devs

    return coeffs


def fit_intercepts(X, coeffs, p, self_mask=False):
    device, dtype = X.device, X.dtype

    if self_mask:
        d = len(coeffs)
        intercepts = torch.zeros(d, device=device, dtype=dtype)
        for j in range(d):
            def f(x):
                x_tensor = torch.tensor(x, device=device, dtype=dtype)
                return torch.sigmoid(X[:, j] * coeffs[j] + x_tensor).mean().item() - p
            intercepts[j] = optimize.bisect(f, -50, 50)
    else:
        d_obs, d_na = coeffs.shape
        intercepts = torch.zeros(d_na, device=device, dtype=dtype)
        for j in range(d_na):
            def f(x):
                x_tensor = torch.tensor(x, device=device, dtype=dtype)
                return torch.sigmoid(X.mv(coeffs[:, j]) + x_tensor).mean().item() - p
            intercepts[j] = optimize.bisect(f, -50, 50)

    return intercepts


def generate_mask(X_true, missing_prop, mask_type="MCAR"):
    p_obs = 0.3
    q_mnar = 0.75

    if mask_type == "MAR":
        mask = MAR_mask(X_true, missing_prop, p_obs)
    elif mask_type == "MNARL":
        mask = MNAR_mask_logistic(X_true, missing_prop, p_obs)
    elif mask_type == "MNARQ":
        mask = MNAR_mask_quantiles(
            X_true,
            missing_prop,
            q_mnar,
            1 - p_obs,
            cut="both",
            MCAR=False,
        )
    else:
        mask = torch.rand(
            X_true.shape,
            device=X_true.device,
            dtype=X_true.dtype
        ) < missing_prop

    return mask.bool()
