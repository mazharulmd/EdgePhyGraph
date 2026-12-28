Device: Intel(R) Xeon(R) Processor @ 2.10GHz (cpu, 1 thread(s)), ieee118, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 13.6 | 5.9 | – | – | 0 | n/m | 13.15 | 17.75 | 18.69 | 0.0 | n/m | n/m |
| ARMA-GNN | 76.4 | 53.4 | – | – | 71,938 | 121,300,480 | 2.86 | 3.17 | 4.19 | 0.0 | 2.1 | n/m |
| PH-STGNN | 78.2 | 55.6 | – | – | 186,771 | 77,113,984 | 5.02 | 5.45 | 5.64 | 0.0 | 2.1 | n/m |
| AMI w/o inversion | 81.5 | 56.5 | 0.238 | 9.5e-04 | 211,037 | 82,791,240 | 5.63 | 5.86 | 6.17 | 0.0 | 4.3 | n/m |
| AMI | 83.9 | 69.2 | 0.131 | 7.3e-06 | 193,021 | 143,515,512 | 9.10 | 10.13 | 10.63 | 0.0 | 3.4 | n/m |
