Device: Intel(R) Xeon(R) Processor @ 2.30GHz (cpu, 1 thread(s)), ieee118, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 13.6 | 5.9 | – | – | 0 | n/m | 15.05 | 16.95 | 18.42 | 0.0 | n/m | n/m |
| ARMA-GNN | 76.4 | 53.5 | – | – | 283,138 | 391,465,984 | 4.61 | 4.81 | 4.97 | 0.0 | 5.1 | n/m |
| PH-STGNN | 78.7 | 56.6 | – | – | 733,971 | 292,001,024 | 10.12 | 10.93 | 11.45 | 0.0 | 4.9 | n/m |
| AMI w/o inversion | 81.5 | 56.5 | 0.238 | 9.5e-04 | 211,037 | 82,791,240 | 5.14 | 6.42 | 6.64 | 0.0 | 2.7 | n/m |
| AMI | 83.9 | 69.2 | 0.131 | 7.3e-06 | 193,021 | 143,515,512 | 10.34 | 11.71 | 13.17 | 0.0 | 3.5 | n/m |
