"""One Seeds dataset, one MCAR mask and one missing rate."""

import argparse
from pathlib import Path

import numpy as np

from run_jfst import run_jfst
from utils import make_mcar, MAE, RMSE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--niter', type=int, default=100)
    parser.add_argument('--batchsize', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=0.7)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--device', default='cpu', help='cpu, cuda:0, or auto')
    args = parser.parse_args()

    data_path = Path(__file__).resolve().parent / 'datasets' / 'seeds.csv'
    complete = np.loadtxt(data_path, delimiter=',', dtype=np.float64)
    missing, mask = make_mcar(complete, missing_rate=0.3, seed=args.seed)
    print(f'Seeds: {complete.shape[0]} rows, {complete.shape[1]} features; '
          f'MCAR p=0.3, seed={args.seed}, missing entries={int(mask.sum())}')

    imputed = run_jfst(
        missing, niter=args.niter, batchsize=args.batchsize,
        alpha=args.alpha, lr=args.lr, device=args.device,
        verbose=True, report_interval=100)

    # Evaluate only after optimization has returned the final imputation.
    print(f'MAE: {MAE(imputed, complete, mask):.6f}')
    print(f'RMSE: {RMSE(imputed, complete, mask):.6f}')


if __name__ == '__main__':
    main()
