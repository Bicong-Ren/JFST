"""Single-run NumPy interface and invertible network construction."""

# Invertible-network setup adapted from TDM: https://github.com/hezgit/TDM/blob/main/run_tdm.py
# JFST adds a single-run NumPy API and explicit device selection.
# Changes present in the October 2026 reviewer snapshot; notice added 2026-12-07.

import numpy as np
import torch
from torch import nn
import FrEIA.framework as Ff
import FrEIA.modules as Fm

from jfst import JFST


def build_projector(n_features, network_depth=3, network_width=2, device='cpu'):
    """Construct the fully connected invertible mapping used by JFST."""
    if n_features < 2:
        raise ValueError('At least two features are required')
    for name, value in (('network_depth', network_depth),
                        ('network_width', network_width)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{name} must be a positive integer')

    def subnet_fc(dims_in, dims_out):
        width = network_width * n_features
        return nn.Sequential(
            nn.Linear(dims_in, width), nn.SELU(),
            nn.Linear(width, width), nn.SELU(),
            nn.Linear(width, dims_out))

    projector = Ff.SequenceINN(n_features)
    for _ in range(network_depth):
        projector.append(Fm.RNVPCouplingBlock, subnet_constructor=subnet_fc)
    return projector.to(device=device, dtype=torch.float64)


def run_jfst(X_missing, *, niter=2000, batchsize=128, lr=1e-2,
             im_lr=None, proj_lr=None, network_depth=3, network_width=2,
             alpha=0.7, noise=0.1, n_pairs=1, normalize_cost=False,
             device='auto', verbose=False, report_interval=100):
    """Impute a NumPy matrix with NaN entries and return a completed matrix.

    Seed the random generators before calling this function when deterministic
    initialization and batch sampling are desired. Computation uses float64.
    """
    X_missing = np.asarray(X_missing, dtype=np.float64)
    if X_missing.ndim != 2 or X_missing.shape[0] < 4 or X_missing.shape[1] < 2:
        raise ValueError('X_missing must have at least four rows and two features')
    if np.isinf(X_missing).any():
        raise ValueError('Observed values must be finite')
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    projector = build_projector(X_missing.shape[1], network_depth,
                                network_width, device)
    imputer = JFST(
        projector, im_lr=lr if im_lr is None else im_lr,
        proj_lr=lr if proj_lr is None else proj_lr,
        niter=niter, batchsize=batchsize, n_pairs=n_pairs, noise=noise,
        alpha=alpha, normalize_cost=normalize_cost)
    X = torch.from_numpy(X_missing).to(device=device, dtype=torch.float64)
    completed = imputer.fit_transform(X, verbose=verbose,
                                      report_interval=report_interval)
    return completed.cpu().numpy()
