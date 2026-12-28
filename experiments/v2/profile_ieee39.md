Device: Intel(R) Xeon(R) Processor @ 2.10GHz (cpu, 1 thread(s)), ieee39, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 21.9 | 14.0 | – | – | 0 | n/m | 1.95 | 2.25 | 2.60 | 0.0 | n/m | n/m |
| ARMA-GNN | 83.0 | 65.6 | – | – | 71,938 | 30,626,176 | 1.48 | 1.58 | 1.65 | 0.0 | 0.7 | n/m |
| PH-STGNN | 92.5 | 77.7 | – | – | 186,771 | 27,445,760 | 2.76 | 2.92 | 3.12 | 0.0 | 0.5 | n/m |
| AMI w/o inversion | 85.7 | 75.5 | 0.385 | 7.9e-04 | 211,037 | 29,316,322 | 3.38 | 3.70 | 5.23 | 0.0 | 1.1 | n/m |
| AMI | 94.5 | 80.1 | 0.242 | 1.7e-05 | 193,021 | 28,548,258 | 5.09 | 5.26 | 5.69 | 0.0 | 1.1 | n/m |
