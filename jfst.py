"""JFST optimization with a fixed number of iterations."""

# Adapted from TDM's imputation loop: https://github.com/hezgit/TDM/blob/main/tdm.py
# JFST changes include feature–structure FGW coupling and final-iterate output.
# Changes present in the October 2026 reviewer snapshot; notice added 2026-12-07.

import numpy as np
import ot
import torch
from torch import nn

from utils import nanmean


class JFST:
    """Jointly optimize missing entries and an invertible projector.

    Input is a two-dimensional tensor with NaN at missing positions. The
    projector must return (latent_samples, log_jacobian), as SequenceINN does.
    """

    def __init__(self, projector: nn.Module, im_lr=1e-2, proj_lr=1e-2,
                 niter=2000, batchsize=128, n_pairs=1, noise=0.1,
                 alpha=0.7, normalize_cost=False):
        for name, value in (('niter', niter), ('batchsize', batchsize),
                            ('n_pairs', n_pairs)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be in [0, 1]')
        if not all(np.isfinite(v) and v > 0 for v in (im_lr, proj_lr)):
            raise ValueError('learning rates must be finite and positive')
        if not np.isfinite(noise) or noise < 0:
            raise ValueError('noise must be finite and nonnegative')
        self.projector = projector
        self.im_lr, self.proj_lr = im_lr, proj_lr
        self.niter, self.batchsize = niter, batchsize
        self.n_pairs, self.noise = n_pairs, noise
        self.alpha, self.normalize_cost = alpha, normalize_cost

    def fit_transform(self, X, verbose=False, report_interval=100):
        """Return the completed tensor after the final optimization iteration."""
        if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2:
            raise ValueError('X must have at least four rows and two features')
        if bool(torch.isinf(X).any()):
            raise ValueError('X must contain finite observed values or NaN')
        if not isinstance(report_interval, int) or report_interval < 1:
            raise ValueError('report_interval must be a positive integer')
        parameter = next(self.projector.parameters())
        device, dtype = parameter.device, parameter.dtype
        X = X.clone().to(device=device, dtype=dtype)
        n = X.shape[0]

        if self.batchsize > n // 2:
            self.batchsize = max(1, 2 ** int(np.log2(n // 2)))

        mask = torch.isnan(X)
        has_missing = bool(mask.any())
        if has_missing:
            rand_noise = torch.randn(mask.shape, device=device, dtype=dtype)
            imps = (self.noise * rand_noise + nanmean(X, 0))[mask]
            imps.requires_grad = True
            im_optimizer = torch.optim.RMSprop([imps], lr=self.im_lr)
        proj_optimizer = torch.optim.RMSprop(self.projector.parameters(),
                                             lr=self.proj_lr)

        for i in range(self.niter):
            completed = X.detach().clone()
            if has_missing:
                completed[mask] = imps
            im_loss = torch.zeros((), device=device, dtype=dtype)
            proj_loss = torch.zeros((), device=device, dtype=dtype)

            for _ in range(self.n_pairs):
                idx1 = torch.from_numpy(np.random.choice(
                    n, self.batchsize, replace=False)).to(device, dtype=torch.long)
                idx2 = torch.from_numpy(np.random.choice(
                    n, self.batchsize, replace=False)).to(device, dtype=torch.long)
                X1 = completed.index_select(0, idx1)
                X2 = completed.index_select(0, idx2)
                Z1, _ = self.projector(X1)
                Z2, _ = self.projector(X2)

                # Euclidean distances, without squaring or implicit rescaling.
                M = torch.cdist(Z1, Z2, p=2)
                C1 = torch.cdist(Z1, Z1, p=2)
                C2 = torch.cdist(Z2, Z2, p=2)
                if self.normalize_cost:
                    M = M / (M.max() + 1e-12)
                    C1 = C1 / (C1.max() + 1e-12)
                    C2 = C2 / (C2.max() + 1e-12)

                bs = Z1.shape[0]
                a = np.full((bs,), 1.0 / bs, dtype=np.float64)
                b = np.full((bs,), 1.0 / bs, dtype=np.float64)
                T_np = ot.gromov.fused_gromov_wasserstein(
                    M.detach().cpu().numpy().astype(np.float64),
                    C1.detach().cpu().numpy().astype(np.float64),
                    C2.detach().cpu().numpy().astype(np.float64),
                    a, b, loss_fun='square_loss', alpha=float(self.alpha))
                T = torch.from_numpy(T_np).to(device=device, dtype=dtype)

                # The coupling is fixed; gradients propagate through M.
                loss = torch.sum(T * M)
                im_loss = im_loss + loss
                proj_loss = proj_loss + loss

            if not bool(torch.isfinite(im_loss)):
                raise FloatingPointError(f'Nonfinite loss at iteration {i + 1}')
            if has_missing:
                im_optimizer.zero_grad()
                im_loss.backward(retain_graph=True)
                im_optimizer.step()
            proj_optimizer.zero_grad()
            proj_loss.backward()
            proj_optimizer.step()

            if verbose and ((i + 1) % report_interval == 0 or i == self.niter - 1):
                print(f'Iteration {i + 1}/{self.niter}: loss={im_loss.item():.6f}')

        completed = X.detach().clone()
        if has_missing:
            completed[mask] = imps.detach()
        if not bool(torch.isfinite(completed).all()):
            raise FloatingPointError('Nonfinite final imputation')
        return completed.detach()
