# Base reproduction

Ten-seed runs are the intended experiment; inspect the run count below.

| Dataset | Paper MLP + Autoscale | Reproduced mean +/- SD | Gap (pp) | Runs |
|---|---:|---:|---:|---:|
| Cora | 87.39% | 88.21 +/- 1.08% | +0.82 | 10 |
| PubMed | 89.33% | 89.70 +/- 0.56% | +0.37 | 10 |

## All training-label-only results

| Dataset | Predictor | Method | Accuracy (%) | Macro-F1 | C&S/base gain (pp) |
|---|---|---|---:|---:|---:|
| Cora | label_propagation | lp | 84.50 +/- 1.00 | 0.8351 | n/a |
| Cora | linear_raw | base | 70.02 +/- 2.33 | 0.6689 | +0.00 |
| Cora | linear_raw | correct_autoscale | 82.01 +/- 4.36 | 0.7976 | +11.99 |
| Cora | linear_raw | correct_fixed | 83.54 +/- 1.69 | 0.8236 | +13.52 |
| Cora | linear_raw | cs_autoscale | 87.34 +/- 0.99 | 0.8607 | +17.32 |
| Cora | linear_raw | cs_fixed | 87.05 +/- 0.87 | 0.8584 | +17.03 |
| Cora | linear_raw | smooth | 87.18 +/- 0.83 | 0.8588 | +17.16 |
| Cora | linear_spectral | base | 71.40 +/- 2.58 | 0.6825 | +0.00 |
| Cora | linear_spectral | correct_autoscale | 82.60 +/- 3.71 | 0.8048 | +11.20 |
| Cora | linear_spectral | correct_fixed | 83.25 +/- 1.65 | 0.8209 | +11.85 |
| Cora | linear_spectral | cs_autoscale | 87.27 +/- 1.32 | 0.8593 | +15.87 |
| Cora | linear_spectral | cs_fixed | 87.45 +/- 1.16 | 0.8630 | +16.05 |
| Cora | linear_spectral | smooth | 87.25 +/- 1.00 | 0.8599 | +15.85 |
| Cora | mlp_raw | base | 75.02 +/- 2.34 | 0.7255 | +0.00 |
| Cora | mlp_raw | correct_autoscale | 77.07 +/- 3.88 | 0.7492 | +2.05 |
| Cora | mlp_raw | correct_fixed | 77.93 +/- 3.52 | 0.7633 | +2.92 |
| Cora | mlp_raw | cs_autoscale | 88.27 +/- 1.52 | 0.8699 | +13.25 |
| Cora | mlp_raw | cs_fixed | 88.10 +/- 1.68 | 0.8698 | +13.08 |
| Cora | mlp_raw | smooth | 87.99 +/- 1.45 | 0.8681 | +12.97 |
| Cora | mlp_spectral | base | 76.59 +/- 2.15 | 0.7413 | +0.00 |
| Cora | mlp_spectral | correct_autoscale | 77.14 +/- 2.38 | 0.7483 | +0.55 |
| Cora | mlp_spectral | correct_fixed | 78.73 +/- 2.80 | 0.7727 | +2.14 |
| Cora | mlp_spectral | cs_autoscale | 88.21 +/- 1.08 | 0.8697 | +11.62 |
| Cora | mlp_spectral | cs_fixed | 88.15 +/- 1.09 | 0.8709 | +11.57 |
| Cora | mlp_spectral | smooth | 88.27 +/- 1.00 | 0.8715 | +11.68 |
| PubMed | label_propagation | lp | 83.78 +/- 0.45 | 0.8257 | n/a |
| PubMed | linear_raw | base | 85.27 +/- 0.62 | 0.8520 | +0.00 |
| PubMed | linear_raw | correct_autoscale | 88.09 +/- 0.35 | 0.8780 | +2.82 |
| PubMed | linear_raw | correct_fixed | 85.93 +/- 0.27 | 0.8568 | +0.65 |
| PubMed | linear_raw | cs_autoscale | 88.53 +/- 0.49 | 0.8812 | +3.25 |
| PubMed | linear_raw | cs_fixed | 88.20 +/- 0.41 | 0.8782 | +2.92 |
| PubMed | linear_raw | smooth | 88.27 +/- 0.51 | 0.8783 | +2.99 |
| PubMed | linear_spectral | base | 87.07 +/- 0.40 | 0.8686 | +0.00 |
| PubMed | linear_spectral | correct_autoscale | 88.64 +/- 0.39 | 0.8830 | +1.56 |
| PubMed | linear_spectral | correct_fixed | 87.21 +/- 0.39 | 0.8699 | +0.14 |
| PubMed | linear_spectral | cs_autoscale | 88.78 +/- 0.39 | 0.8839 | +1.71 |
| PubMed | linear_spectral | cs_fixed | 88.66 +/- 0.37 | 0.8830 | +1.59 |
| PubMed | linear_spectral | smooth | 88.63 +/- 0.36 | 0.8827 | +1.55 |
| PubMed | mlp_raw | base | 87.61 +/- 0.50 | 0.8747 | +0.00 |
| PubMed | mlp_raw | correct_autoscale | 87.68 +/- 0.49 | 0.8753 | +0.07 |
| PubMed | mlp_raw | correct_fixed | 87.62 +/- 0.50 | 0.8748 | +0.01 |
| PubMed | mlp_raw | cs_autoscale | 89.76 +/- 0.48 | 0.8935 | +2.15 |
| PubMed | mlp_raw | cs_fixed | 89.72 +/- 0.47 | 0.8930 | +2.10 |
| PubMed | mlp_raw | smooth | 89.72 +/- 0.47 | 0.8931 | +2.11 |
| PubMed | mlp_spectral | base | 89.01 +/- 0.57 | 0.8871 | +0.00 |
| PubMed | mlp_spectral | correct_autoscale | 89.01 +/- 0.56 | 0.8871 | +0.00 |
| PubMed | mlp_spectral | correct_fixed | 88.99 +/- 0.57 | 0.8869 | -0.02 |
| PubMed | mlp_spectral | cs_autoscale | 89.70 +/- 0.56 | 0.8931 | +0.69 |
| PubMed | mlp_spectral | cs_fixed | 89.68 +/- 0.55 | 0.8929 | +0.67 |
| PubMed | mlp_spectral | smooth | 89.69 +/- 0.57 | 0.8930 | +0.68 |

Table 4 variants (validation labels added only during final smoothing) are separately labeled in summary.csv.
The reference is the supplied arXiv v2 PDF. Actual Planetoid edge counts and unpublished original splits/settings limit exact score replication.
