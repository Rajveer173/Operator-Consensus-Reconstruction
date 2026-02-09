# Operator-Consensus Reconstruction

This repository contains a reference implementation of **Operator-Consensus Reconstruction (OCR)**, an unsupervised method for reconstructing data composed of multiple locally linear structures.

## Motivation

Global linear methods such as PCA assume a single subspace for all data points. This assumption fails when data lies on multiple locally linear but globally incompatible structures. OCR relaxes this assumption by reconstructing each point using a consensus of neighboring local linear operators.

## Method Overview

1. Estimate local linear reconstruction operators via SVD from point neighborhoods.
2. Measure agreement between neighboring operators using the Frobenius inner product.
3. Reconstruct each point using a weighted combination of neighboring operators.

## Files

- `ocr.py` -- Reference implementation (NumPy/SciPy)
- `paper.md` -- Paper draft
- `requirements.txt` -- Dependencies
- `figures/` -- Output directory for generated plots

## Requirements

```
numpy
scipy
matplotlib
```

Install with:

```bash
pip install -r requirements.txt
```

## Running the Code

```bash
python ocr.py
```

This generates synthetic data consisting of intersecting linear subspaces, runs both global PCA and OCR reconstruction, prints reconstruction errors, and saves comparison plots to the `figures/` directory.

## Citation

If you use this code in your research, please cite:

```
Operator-Consensus Reconstruction for Unsupervised Piecewise-Linear Data
```

## License

MIT
