Device: Intel(R) Xeon(R) Processor @ 2.30GHz (cpu, 1 thread(s)), ieee39, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 21.9 | 14.0 | – | – | 0 | n/m | 1.45 | 1.64 | 1.69 | 0.0 | n/m | n/m |
| ARMA-GNN | 84.6 | 70.4 | – | – | 283,138 | 110,453,504 | 1.96 | 2.02 | 2.05 | 0.0 | 1.6 | n/m |
| PH-STGNN | 91.5 | 79.8 | – | – | 733,971 | 104,829,952 | 3.11 | 3.20 | 3.31 | 0.0 | 2.0 | n/m |
| AMI w/o inversion | 85.7 | 75.5 | 0.385 | 7.9e-04 | 211,037 | 29,316,322 | 2.54 | 2.68 | 2.91 | 0.0 | 1.1 | n/m |
| AMI | 94.5 | 80.1 | 0.242 | 1.7e-05 | 193,021 | 28,548,258 | 4.49 | 5.90 | 6.39 | 0.0 | 1.1 | n/m |
