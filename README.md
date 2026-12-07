# Joint Feature–Structure Transport for Missing Data Imputation

This repository provides a reference implementation of JFST for tabular missing-data imputation.

## Dependencies

See [requirements.txt](requirements.txt).

## Data

Input is a numeric NumPy matrix with missing entries marked as `np.nan`.

The demo uses [datasets/seeds.csv](datasets/seeds.csv), a standardized version of the [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) with class labels removed. 

## Run JFST

```bash
python demo.py
```

## Acknowledgment

We gratefully thank the authors for the following software and datasets:

- [TDM](https://github.com/hezgit/TDM) (We adapted the implementation of distribution matching)
- [MissingDataOT](https://github.com/BorisMuzellec/MissingDataOT) (Data preparation, mask generation, and evaluation utilities acknowledged by TDM)
- [FrEIA](https://github.com/vislearn/FrEIA) (We used the implementations of invertible neural networks)
- [POT](https://github.com/PythonOT/POT) (We used the fused Gromov–Wasserstein solver)
- [HyperImpute](https://github.com/vanderschaarlab/hyperimpute) (We used the implementations of several baselines)
- [UCI Datasets](https://archive.ics.uci.edu/) (We used the datasets for evaluation)
