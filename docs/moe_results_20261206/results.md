# Fixed-budget MoE formal evidence

All model and backend selection uses validation data. No test-set selection is included.

| Model | Selected epoch | Accuracy % | Macro-F1 % | vs D0 (pp) | vs D1 (pp) | Steps by epoch |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | 2 | 95.0500 | 95.0499 | +0.0500 | +0.0000 | [3563, 3563, 3563] |
| N1 | 1 | 95.0000 | 94.9991 | +0.0000 | -0.0500 | [3563, 3563, 3563] |
| A | 2 | 95.1500 | 95.1462 | +0.1500 | +0.1000 | [3563, 3563, 3563] |

Frozen quality floor: 94.0000%. MoE passed: True.

D0 is the original prepared Dense baseline. D1 is the equally continued Dense control.

| Model | Class index | Precision % | Recall % | F1 % |
| --- | --- | --- | --- | --- |
| D1 | 0 | 95.892 | 94.933 | 95.410 |
| D1 | 1 | 98.868 | 99.000 | 98.934 |
| D1 | 2 | 93.597 | 91.600 | 92.588 |
| D1 | 3 | 91.909 | 94.667 | 93.268 |
| N1 | 0 | 95.828 | 94.933 | 95.378 |
| N1 | 1 | 98.803 | 99.067 | 98.935 |
| N1 | 2 | 93.162 | 91.733 | 92.442 |
| N1 | 3 | 92.237 | 94.267 | 93.241 |
| A | 0 | 96.159 | 95.133 | 95.643 |
| A | 1 | 98.673 | 99.133 | 98.903 |
| A | 2 | 93.892 | 91.200 | 92.526 |
| A | 3 | 91.946 | 95.133 | 93.512 |

## Resource accounting

Epoch wall time below includes validation, but excludes subsequent checkpoint serialization. The GPU budget ledger charges whole-job wall time including CPU and I/O; it is not summed CUDA kernel time.

| Model | Epoch train + validation seconds |
| --- | --- |
| D1 | 1223.65 |
| N1 | 966.83 |
| A | 1153.86 |

Total job budget charged at report generation: 12764.00 seconds.

Whole-device GPU samples are separate CSV logs; they include the desktop and cannot be called model-only peak memory.

| Model | 10-second samples | Sampled whole-GPU max MiB | Mean GPU utilization % | Mean GPU power W | Sampled max temperature C |
| --- | --- | --- | --- | --- | --- |
| D1 | 119 | 1985 | 95.1 | 54.0 | 83 |
| N1 | 96 | 1613 | 94.5 | 55.9 | 82 |
| A | 115 | 1959 | 89.5 | 55.3 | 82 |

## Parameters

| Model | Total | Router | Active transformer matrix parameters/token |
| --- | --- | --- | --- |
| D1 | 108894724 | 0 | 84934656 |
| N1 | 94729732 | 0 | 70778880 |
| A | 108903952 | 9228 | 70788096 |

Activated parameters count transformer matrices only. Embedding lookup rows, LayerNorm, biases and the sample-level classifier are not included in that column; total parameters include them.

## screen

| Case | Batch | Rounds | P50 ms | P95 ms | P99 ms | texts/s | Executed GFLOPs/text | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N1_loop_bfloat16_sdpa_valid_only_False | 1 | 3 | 6.905 | 10.690 | 14.065 | 139.6 | 16.6158 | 207.6 |
| N1_loop_bfloat16_sdpa_valid_only_False | 8 | 3 | 9.611 | 11.625 | 13.091 | 823.6 | 16.6158 | 221.5 |
| N1_loop_bfloat16_sdpa_valid_only_False | 32 | 3 | 30.338 | 32.089 | 33.379 | 1054.0 | 16.6158 | 266.5 |
| A_grouped_bfloat16_sdpa_valid_only_False | 1 | 3 | 13.753 | 23.367 | 30.379 | 67.6 | 16.6168 | 237.6 |
| A_grouped_bfloat16_sdpa_valid_only_False | 8 | 3 | 14.904 | 20.262 | 25.020 | 517.7 | 16.6168 | 250.6 |
| A_grouped_bfloat16_sdpa_valid_only_False | 32 | 3 | 36.034 | 40.729 | 43.933 | 844.0 | 16.6168 | 296.3 |
| A_packed_loop_bfloat16_sdpa_valid_only_False | 1 | 3 | 12.605 | 17.870 | 22.202 | 76.3 | 16.6168 | 237.4 |
| A_packed_loop_bfloat16_sdpa_valid_only_False | 8 | 3 | 15.124 | 20.155 | 23.104 | 525.1 | 16.6168 | 250.6 |
| A_packed_loop_bfloat16_sdpa_valid_only_False | 32 | 3 | 35.306 | 39.989 | 45.251 | 897.0 | 16.6168 | 296.3 |
| A_bmm_bfloat16_sdpa_compute_all_False | 1 | 3 | 10.969 | 15.944 | 19.722 | 85.6 | 20.3235 | 238.8 |
| A_bmm_bfloat16_sdpa_compute_all_False | 8 | 3 | 13.718 | 16.947 | 19.472 | 559.6 | 19.8119 | 260.5 |
| A_bmm_bfloat16_sdpa_compute_all_False | 32 | 3 | 42.249 | 43.977 | 45.223 | 757.0 | 19.7818 | 323.8 |
| A_bmm_bfloat16_sdpa_valid_only_False | 1 | 3 | 11.844 | 17.247 | 21.210 | 81.2 | 17.1531 | 238.9 |
| A_bmm_bfloat16_sdpa_valid_only_False | 8 | 3 | 14.194 | 17.242 | 20.185 | 545.0 | 16.8254 | 250.6 |
| A_bmm_bfloat16_sdpa_valid_only_False | 32 | 3 | 36.478 | 40.570 | 43.233 | 891.0 | 16.7647 | 296.3 |
| D1_loop_bfloat16_sdpa_compute_all_False | 1 | 3 | 6.246 | 10.918 | 13.818 | 148.1 | 22.3473 | 237.2 |
| D1_loop_bfloat16_sdpa_compute_all_False | 8 | 3 | 10.724 | 11.615 | 12.794 | 780.9 | 22.3473 | 250.4 |
| D1_loop_bfloat16_sdpa_compute_all_False | 32 | 3 | 35.617 | 36.342 | 36.712 | 910.9 | 22.3473 | 296.1 |
| A_loop_bfloat16_sdpa_valid_only_False | 1 | 3 | 12.473 | 19.239 | 23.890 | 79.7 | 16.6168 | 237.4 |
| A_loop_bfloat16_sdpa_valid_only_False | 8 | 3 | 14.763 | 20.976 | 24.700 | 535.9 | 16.6168 | 250.6 |
| A_loop_bfloat16_sdpa_valid_only_False | 32 | 3 | 34.580 | 39.049 | 43.747 | 926.2 | 16.6168 | 296.3 |
| A_packed_loop_bfloat16_sdpa_compute_all_False | 1 | 3 | 10.975 | 15.381 | 19.871 | 89.5 | 18.7257 | 237.4 |
| A_packed_loop_bfloat16_sdpa_compute_all_False | 8 | 3 | 13.298 | 17.933 | 23.420 | 597.3 | 18.7257 | 250.6 |
| A_packed_loop_bfloat16_sdpa_compute_all_False | 32 | 3 | 38.289 | 40.110 | 42.397 | 836.0 | 18.7257 | 296.3 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 1 | 3 | 11.154 | 17.555 | 20.899 | 88.6 | 18.7257 | 237.4 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 8 | 3 | 11.658 | 15.712 | 22.793 | 644.0 | 18.7257 | 250.6 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 32 | 3 | 36.572 | 38.253 | 40.506 | 878.7 | 18.7257 | 296.3 |
| A_grouped_bfloat16_sdpa_compute_all_False | 1 | 3 | 11.479 | 17.724 | 20.885 | 86.5 | 18.7257 | 237.4 |
| A_grouped_bfloat16_sdpa_compute_all_False | 8 | 3 | 13.845 | 19.250 | 22.889 | 547.8 | 18.7257 | 251.7 |
| A_grouped_bfloat16_sdpa_compute_all_False | 32 | 3 | 39.423 | 41.291 | 42.752 | 813.6 | 18.7257 | 296.5 |
| A_packed_top1_bfloat16_sdpa_valid_only_False | 1 | 3 | 11.344 | 16.323 | 21.030 | 79.7 | 16.6168 | 237.4 |
| A_packed_top1_bfloat16_sdpa_valid_only_False | 8 | 3 | 13.722 | 18.715 | 21.715 | 554.1 | 16.6168 | 250.6 |
| A_packed_top1_bfloat16_sdpa_valid_only_False | 32 | 3 | 33.711 | 36.972 | 41.988 | 950.3 | 16.6168 | 296.3 |
| D1_loop_bfloat16_sdpa_valid_only_False | 1 | 3 | 7.233 | 11.278 | 13.682 | 123.9 | 18.1320 | 237.4 |
| D1_loop_bfloat16_sdpa_valid_only_False | 8 | 3 | 10.512 | 12.961 | 14.452 | 762.7 | 18.1320 | 250.4 |
| D1_loop_bfloat16_sdpa_valid_only_False | 32 | 3 | 32.839 | 34.866 | 35.667 | 982.8 | 18.1320 | 296.1 |
| N1_loop_bfloat16_sdpa_compute_all_False | 1 | 3 | 6.163 | 8.830 | 11.659 | 156.9 | 18.7234 | 207.6 |
| N1_loop_bfloat16_sdpa_compute_all_False | 8 | 3 | 9.182 | 10.331 | 12.061 | 899.4 | 18.7234 | 221.5 |
| N1_loop_bfloat16_sdpa_compute_all_False | 32 | 3 | 30.535 | 31.770 | 32.511 | 1063.4 | 18.7234 | 266.5 |
| A_loop_bfloat16_sdpa_compute_all_False | 1 | 3 | 11.613 | 18.647 | 23.817 | 80.1 | 18.7257 | 237.4 |
| A_loop_bfloat16_sdpa_compute_all_False | 8 | 3 | 13.567 | 18.022 | 20.579 | 575.2 | 18.7257 | 250.6 |
| A_loop_bfloat16_sdpa_compute_all_False | 32 | 3 | 37.712 | 39.666 | 41.402 | 847.0 | 18.7257 | 296.3 |

## confirmation

| Case | Batch | Rounds | P50 ms | P95 ms | P99 ms | texts/s | Executed GFLOPs/text | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1_loop_bfloat16_sdpa_compute_all_False | 1 | 5 | 5.957 | 8.778 | 10.874 | 167.0 | 22.3473 | 237.2 |
| D1_loop_bfloat16_sdpa_compute_all_False | 8 | 5 | 10.788 | 12.962 | 14.366 | 773.0 | 22.3473 | 250.4 |
| D1_loop_bfloat16_sdpa_compute_all_False | 32 | 5 | 35.501 | 36.242 | 36.855 | 907.4 | 22.3473 | 296.1 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 1 | 5 | 9.570 | 14.958 | 18.005 | 94.3 | 18.7257 | 237.4 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 8 | 5 | 11.909 | 17.329 | 20.391 | 637.8 | 18.7257 | 250.6 |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 32 | 5 | 37.049 | 38.728 | 40.528 | 870.9 | 18.7257 | 296.3 |
| N1_loop_bfloat16_sdpa_compute_all_False | 1 | 5 | 5.477 | 7.728 | 9.255 | 165.8 | 18.7234 | 207.6 |
| N1_loop_bfloat16_sdpa_compute_all_False | 8 | 5 | 9.213 | 9.865 | 10.802 | 892.8 | 18.7234 | 221.5 |
| N1_loop_bfloat16_sdpa_compute_all_False | 32 | 5 | 30.376 | 30.932 | 31.504 | 1067.6 | 18.7234 | 266.5 |
| A_loop_bfloat16_sdpa_compute_all_False | 1 | 5 | 9.990 | 13.289 | 15.258 | 93.8 | 18.7257 | 237.4 |
| A_loop_bfloat16_sdpa_compute_all_False | 8 | 5 | 12.609 | 15.747 | 17.198 | 614.9 | 18.7257 | 250.6 |
| A_loop_bfloat16_sdpa_compute_all_False | 32 | 5 | 37.737 | 38.820 | 39.657 | 847.9 | 18.7257 | 296.3 |

## sensitivity

| Case | Batch | Rounds | P50 ms | P95 ms | P99 ms | texts/s | Executed GFLOPs/text | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1_loop_float32_eager_compute_all_False | 1 | 1 | 8.231 | 11.878 | 14.279 | 126.6 | 22.3473 | 434.0 |
| D1_loop_float32_eager_compute_all_False | 8 | 1 | 39.368 | 40.493 | 41.095 | 205.7 | 22.3473 | 464.5 |
| D1_loop_float32_eager_compute_all_False | 32 | 1 | 157.750 | 159.788 | 162.681 | 203.4 | 22.3473 | 572.5 |
| D1_loop_bfloat16_sdpa_compute_all_True | 1 | 1 | 5.883 | 6.917 | 7.524 | 170.8 | 9.2147 | 236.4 |
| D1_loop_bfloat16_sdpa_compute_all_True | 8 | 1 | 7.366 | 10.627 | 11.225 | 1069.8 | 14.1677 | 249.7 |
| D1_loop_bfloat16_sdpa_compute_all_True | 32 | 1 | 32.873 | 36.282 | 36.771 | 1049.0 | 18.8061 | 295.8 |
| A_loop_float32_eager_compute_all_False | 1 | 1 | 11.697 | 14.391 | 17.901 | 85.9 | 18.7257 | 434.2 |
| A_loop_float32_eager_compute_all_False | 8 | 1 | 39.586 | 41.115 | 42.218 | 200.6 | 18.7257 | 464.7 |
| A_loop_float32_eager_compute_all_False | 32 | 1 | 138.821 | 140.038 | 142.475 | 230.3 | 18.7257 | 572.7 |
| A_packed_top1_bfloat16_sdpa_compute_all_True | 1 | 1 | 10.181 | 16.732 | 18.306 | 101.0 | 7.6994 | 236.6 |
| A_packed_top1_bfloat16_sdpa_compute_all_True | 8 | 1 | 10.129 | 14.252 | 15.746 | 686.5 | 11.8523 | 249.9 |
| A_packed_top1_bfloat16_sdpa_compute_all_True | 32 | 1 | 33.575 | 37.996 | 38.514 | 982.5 | 15.7477 | 296.0 |
| N1_loop_bfloat16_sdpa_compute_all_True | 1 | 1 | 6.435 | 8.521 | 10.191 | 157.1 | 7.6984 | 206.8 |
| N1_loop_bfloat16_sdpa_compute_all_True | 8 | 1 | 6.518 | 9.268 | 9.815 | 1230.7 | 11.8508 | 221.0 |
| N1_loop_bfloat16_sdpa_compute_all_True | 32 | 1 | 28.320 | 31.728 | 32.226 | 1224.1 | 15.7458 | 266.2 |
| N1_loop_float32_eager_compute_all_False | 1 | 1 | 7.320 | 8.350 | 9.464 | 143.9 | 18.7234 | 380.0 |
| N1_loop_float32_eager_compute_all_False | 8 | 1 | 33.585 | 34.090 | 34.366 | 241.4 | 18.7234 | 410.5 |
| N1_loop_float32_eager_compute_all_False | 32 | 1 | 134.286 | 134.851 | 135.138 | 237.8 | 18.7234 | 518.5 |
| A_loop_bfloat16_sdpa_compute_all_True | 1 | 1 | 10.465 | 14.373 | 20.527 | 94.0 | 7.6994 | 236.6 |
| A_loop_bfloat16_sdpa_compute_all_True | 8 | 1 | 10.389 | 12.413 | 13.342 | 747.2 | 11.8523 | 249.9 |
| A_loop_bfloat16_sdpa_compute_all_True | 32 | 1 | 34.423 | 39.083 | 40.169 | 972.8 | 15.7477 | 296.0 |

## Frozen H2 decision

Supported in this run: False.

| Batch | P50 change % (positive = faster) | Throughput change % | P95 ratio | P99 ratio | Pass |
| --- | --- | --- | --- | --- | --- |
| 1 | -64.76 | -41.59 | 1.704 | 1.656 | False |
| 8 | -10.50 | -17.41 | 1.337 | 1.419 | False |
| 32 | -4.36 | -4.01 | 1.069 | 1.100 | False |

## Backend quality and availability

| Case | Accuracy % | Macro-F1 % | Eligible | Full-validation prediction disagreements | Unavailable reason |
| --- | --- | --- | --- | --- | --- |
| A_bmm_bfloat16_sdpa_compute_all_False | 95.1500 | 95.1464 | False | 0 |  |
| A_bmm_bfloat16_sdpa_valid_only_False | 95.1500 | 95.1464 | False | 0 |  |
| A_grouped_bfloat16_sdpa_compute_all_False | 95.1500 | 95.1464 | False | 0 |  |
| A_grouped_bfloat16_sdpa_valid_only_False | 95.1500 | 95.1464 | False | 0 |  |
| A_loop_bfloat16_sdpa_compute_all_False | 95.1500 | 95.1464 | True | 0 |  |
| A_loop_bfloat16_sdpa_compute_all_True | 95.1500 | 95.1464 | True | 0 |  |
| A_loop_bfloat16_sdpa_valid_only_False | 95.1500 | 95.1464 | True | 0 |  |
| A_loop_float32_eager_compute_all_False | 95.1500 | 95.1462 | True | 0 |  |
| A_packed_loop_bfloat16_sdpa_compute_all_False | 95.1500 | 95.1464 | True | 0 |  |
| A_packed_loop_bfloat16_sdpa_valid_only_False | 95.1500 | 95.1464 | True | 0 |  |
| A_packed_top1_bfloat16_sdpa_compute_all_False | 95.1500 | 95.1464 | True | 0 |  |
| A_packed_top1_bfloat16_sdpa_compute_all_True | 95.1500 | 95.1464 | True | 0 |  |
| A_packed_top1_bfloat16_sdpa_valid_only_False | 95.1500 | 95.1464 | True | 0 |  |
| D0_loop_bfloat16_sdpa_compute_all_False | 95.0167 | 95.0132 | True | 0 |  |
| D0_loop_bfloat16_sdpa_valid_only_False | 95.0167 | 95.0132 | True | 0 |  |
| D1_loop_bfloat16_sdpa_compute_all_False | 95.0167 | 95.0163 | True | 0 |  |
| D1_loop_bfloat16_sdpa_compute_all_True | 95.0167 | 95.0163 | True | 0 |  |
| D1_loop_bfloat16_sdpa_valid_only_False | 95.0167 | 95.0163 | True | 0 |  |
| D1_loop_float32_eager_compute_all_False | 95.0500 | 95.0499 | True | 0 |  |
| N1_loop_bfloat16_sdpa_compute_all_False | 95.0000 | 94.9991 | True | 0 |  |
| N1_loop_bfloat16_sdpa_compute_all_True | 95.0000 | 94.9991 | True | 0 |  |
| N1_loop_bfloat16_sdpa_valid_only_False | 95.0000 | 94.9991 | True | 0 |  |
| N1_loop_float32_eager_compute_all_False | 95.0000 | 94.9991 | True | 0 |  |

## Exploratory paired validation evidence

exploratory, conditional on selected weights; validation is also used for epoch selection; not an independent test or across-seed interval; frozen gates unchanged

| Comparison | Accuracy difference pp | Paired 95% interval pp | MoE only correct | Baseline only correct |
| --- | --- | --- | --- | --- |
| A minus D1 | +0.1000 | [-0.1, 0.31666666666666665] | 24 | 18 |
| A minus N1 | +0.1500 | [-0.1, 0.4] | 35 | 26 |

## Operator diagnostics

Profiler ranges include expert GEMMs within dispatch. CPU self-time is instrumented host activity, not additive model latency. Live-minus-cached-route timing is a diagnostic only; cached routing cannot serve new requests. Device timings and CUDA-runtime synchronization counts are unavailable where CUDA events were not observed. CPU scalar/nonzero counts remain observable; their host duration can include waiting for preceding GPU computation, so it is not a pure dispatch penalty.

| Model | Backend | Batch | Live minus route replay ms | Router CPU self ms/forward | Dispatch + GEMM CPU self ms/forward | Dispatch sync calls/forward | CPU scalar reads/forward | CPU nonzero calls/forward | Individual mm within grouped/forward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | loop | 1 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| D1 | loop | 8 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| D1 | loop | 32 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| N1 | loop | 1 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| N1 | loop | 8 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| N1 | loop | 32 | N/A | 0.000 | 0.000 | N/A | 0 | 0 | 0.0 |
| A | loop | 1 | 1.765 | 1.951 | 4.399 | N/A | 0 | 12.0 | 0.0 |
| A | loop | 8 | 0.866 | 1.384 | 7.217 | N/A | 0 | 12.0 | 0.0 |
| A | loop | 32 | 1.131 | 1.153 | 31.606 | N/A | 0 | 12.0 | 0.0 |
| A | packed_top1 | 1 | 0.938 | 1.825 | 6.224 | N/A | 6.0 | 0 | 0.0 |
| A | packed_top1 | 8 | 0.816 | 1.403 | 6.259 | N/A | 6.0 | 0 | 0.0 |
| A | packed_top1 | 32 | 1.322 | 1.156 | 28.589 | N/A | 6.0 | 0 | 0.0 |
| A | packed_loop | 1 | 1.435 | 1.463 | 6.827 | N/A | 6.0 | 0 | 0.0 |
| A | packed_loop | 8 | 0.558 | 1.441 | 6.854 | N/A | 6.0 | 0 | 0.0 |
| A | packed_loop | 32 | 1.614 | 1.860 | 29.890 | N/A | 6.0 | 0 | 0.0 |
| A | bmm | 1 | 1.010 | 1.125 | 5.276 | N/A | 12.0 | 0 | 0.0 |
| A | bmm | 8 | -0.004 | 1.182 | 7.748 | N/A | 12.0 | 0 | 0.0 |
| A | bmm | 32 | 2.333 | 1.084 | 34.882 | N/A | 12.0 | 0 | 0.0 |
| A | grouped | 1 | 0.683 | 1.231 | 5.847 | N/A | 30.0 | 0 | 24.0 |
| A | grouped | 8 | 0.435 | 1.088 | 7.796 | N/A | 30.0 | 0 | 24.0 |
| A | grouped | 32 | 1.569 | 1.181 | 32.776 | N/A | 30.0 | 0 | 24.0 |

## Supplemental CUDA Graph baselines

Same checkpoints and live inputs, all compute_all, BF16+SDPA, fixed length 128. Input copies into graph buffers are included; graph capture is excluded from steady-state timing. Allocated/reserved peaks describe the current benchmark process, including resident inputs, graph pools and library workspace/cache history; they are not isolated model-only minima. Per-cell raw records also retain pre-timing allocation, incremental peaks and capture seconds. Capture seconds exclude model loading and side-stream warmup. This supplement does not replace the frozen main H2 decision.

| Case | Batch | P50 ms | P95 ms | P99 ms | texts/s | Peak allocated MiB | Peak reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 1 | 2.045 | 2.260 | 2.422 | 519.2 | 528.3 | 1122.0 |
| D1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 8 | 9.441 | 10.411 | 10.818 | 857.0 | 528.3 | 1140.0 |
| D1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 32 | 34.893 | 35.604 | 36.976 | 918.1 | 528.3 | 1208.0 |
| N1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 1 | 1.937 | 2.187 | 2.328 | 550.0 | 498.6 | 1060.0 |
| N1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 8 | 8.177 | 9.281 | 9.765 | 999.8 | 499.5 | 1100.0 |
| N1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 32 | 29.641 | 30.335 | 31.473 | 1083.9 | 499.5 | 1168.0 |
| A_packed_top1_bfloat16_sdpa_compute_all_False_eager | 1 | 9.715 | 14.100 | 17.367 | 98.2 | 530.3 | 1184.0 |
| A_packed_top1_bfloat16_sdpa_compute_all_False_eager | 8 | 11.836 | 15.387 | 17.193 | 639.0 | 543.8 | 1118.0 |
| A_packed_top1_bfloat16_sdpa_compute_all_False_eager | 32 | 36.827 | 37.847 | 38.781 | 874.5 | 588.4 | 1226.0 |

## Exploratory larger-batch probe

Three rounds of 64 timed calls at batch 64/128; same checkpoints, validation inputs, compute_all and BF16+SDPA. Dense/Narrow use qualified CUDA Graph replay; MoE uses its live selected backend. This is outside the primary H2 gate. Tail quantiles from this small probe do not establish stable service tail latency.

| Case | Batch | P50 ms | P95 ms | P99 ms | texts/s | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- |
| N1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 64 | 60.618 | 64.615 | 65.726 | 1060.8 | 296.2 |
| N1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 128 | 124.600 | 126.386 | 126.936 | 1027.7 | 305.5 |
| D1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 64 | 71.271 | 73.237 | 74.214 | 902.0 | 344.1 |
| D1_loop_bfloat16_sdpa_compute_all_False_cuda_graph | 128 | 145.631 | 147.379 | 147.807 | 879.0 | 353.4 |
| A_packed_top1_bfloat16_sdpa_compute_all_False_eager | 64 | 70.042 | 74.446 | 75.351 | 944.0 | 436.8 |
| A_packed_top1_bfloat16_sdpa_compute_all_False_eager | 128 | 139.338 | 141.751 | 143.039 | 918.6 | 556.8 |

## Continuous GPU environment checks

Whole-device two-second samples, not allocator peaks; no claim about events between samples. The 1500 MiB check applies only to the restarted BF16 confirmation.

The earlier interrupted confirmation is excluded; its raw measurements and charged time remain archived.

| Completed phase | Samples | Max device MiB | Mean utilization % | Max temperature C | Confirmation samples >1500 MiB |
| --- | --- | --- | --- | --- | --- |
| inference_confirmation | 876 | 630.0 | 67.5 | 82.0 | 0 |
| inference_diagnostics | 51 | 634.0 | 61.9 | 77.0 | None |
| inference_sensitivity | 325 | 816.0 | 76.3 | 81.0 | None |
| inference_cuda_graphs | 575 | 1342.0 | 76.0 | 82.0 | None |
| inference_cuda_graphs_bulk | 163 | 1406.0 | 93.8 | 82.0 | None |

## Scope

- One device and training seed; repeated timing rounds measure local stability.
- Latency tables average each round's percentile; they are not pooled percentiles. Raw per-call CSV files and all per-round values are retained. Throughput is timed separately.
- GPU-resident inputs and synchronized model wall time; tokenization, transfer and service queues are excluded.
- Padding policies are separate cases. Their gains must not be attributed to MoE routing.
- FLOPs use MAC=2 and executed matrix shapes, including BMM dummy rows. Elementwise and dispatch costs are excluded from FLOPs but included in latency.
- Backend screening diagnostics may contain ineligible implementations; only eligible selected cases can support H2.

![Training and validation curves](training_curves.png)

![Inference latency; dots show separate timing rounds](inference_latency.png)
