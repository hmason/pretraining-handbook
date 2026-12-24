# CPU laboratory measurements

Each row averages seeds 11 and 22. Time covers the training loop on one CPU thread. The two scores at right isolate prose and code. Loss is in bits per UTF-8 byte. See [Chapter 20](../20-experiments.md) for controls.

| Study | Model | d | V | Parameters | Tokens | Bytes | Seconds | BPB | Prose | Code |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| architecture | dense | 32 | 320 | 41792 | 3840 | 9668 | 0.143 | 1.617 | 1.421 | 1.860 |
| architecture | dense | 64 | 320 | 116032 | 3840 | 9668 | 0.171 | 0.805 | 0.735 | 0.891 |
| architecture | gqa | 32 | 320 | 39680 | 3840 | 9668 | 0.140 | 1.666 | 1.452 | 1.930 |
| architecture | gqa | 64 | 320 | 107712 | 3840 | 9668 | 0.169 | 0.760 | 0.684 | 0.853 |
| architecture | mqa | 32 | 320 | 38624 | 3840 | 9668 | 0.139 | 1.624 | 1.428 | 1.866 |
| architecture | mqa | 64 | 320 | 103552 | 3840 | 9668 | 0.165 | 0.805 | 0.703 | 0.931 |
| architecture | latent | 32 | 320 | 39120 | 3840 | 9668 | 0.173 | 1.641 | 1.397 | 1.942 |
| architecture | latent | 64 | 320 | 105568 | 3840 | 9668 | 0.201 | 0.776 | 0.686 | 0.888 |
| architecture | window | 32 | 320 | 41792 | 3840 | 9668 | 0.140 | 1.596 | 1.401 | 1.837 |
| architecture | window | 64 | 320 | 116032 | 3840 | 9668 | 0.171 | 0.766 | 0.708 | 0.839 |
| architecture | sparse | 32 | 320 | 41792 | 3840 | 9668 | 0.142 | 1.594 | 1.400 | 1.835 |
| architecture | sparse | 64 | 320 | 116032 | 3840 | 9668 | 0.172 | 0.767 | 0.710 | 0.838 |
| architecture | moe | 32 | 320 | 50560 | 3840 | 9668 | 0.291 | 1.590 | 1.353 | 1.884 |
| architecture | moe | 64 | 320 | 149952 | 3840 | 9668 | 0.330 | 0.783 | 0.708 | 0.876 |
| architecture | selective | 32 | 320 | 43904 | 3840 | 9668 | 0.385 | 1.558 | 1.309 | 1.867 |
| architecture | selective | 64 | 320 | 124352 | 3840 | 9668 | 0.440 | 0.746 | 0.683 | 0.823 |
| architecture | delta | 32 | 320 | 43904 | 3840 | 9668 | 0.789 | 1.537 | 1.294 | 1.838 |
| architecture | delta | 64 | 320 | 124352 | 3840 | 9668 | 0.952 | 0.770 | 0.704 | 0.851 |
| architecture | hybrid | 32 | 320 | 42848 | 3840 | 9668 | 0.461 | 1.588 | 1.380 | 1.846 |
| architecture | hybrid | 64 | 320 | 120192 | 3840 | 9668 | 0.554 | 0.778 | 0.708 | 0.865 |
| architecture | loop | 32 | 320 | 33376 | 3840 | 9668 | 0.125 | 1.686 | 1.440 | 1.991 |
| architecture | loop | 64 | 320 | 82816 | 3840 | 9668 | 0.155 | 0.820 | 0.738 | 0.922 |
| fixed_text | dense | 32 | 288 | 39712 | 8750 | 11694 | 0.318 | 1.790 | 1.580 | 2.051 |
| fixed_shape | dense | 32 | 288 | 45952 | 3840 | 5154 | 0.142 | 3.355 | 3.207 | 3.538 |
| fixed_text | dense | 32 | 320 | 41792 | 4671 | 11694 | 0.171 | 1.387 | 1.236 | 1.575 |
| fixed_shape | dense | 32 | 320 | 45952 | 3840 | 9668 | 0.142 | 1.689 | 1.406 | 2.038 |
| fixed_text | dense | 32 | 384 | 45952 | 4174 | 11694 | 0.156 | 1.510 | 1.261 | 1.819 |
| fixed_shape | dense | 32 | 384 | 45952 | 3840 | 10767 | 0.142 | 1.599 | 1.337 | 1.924 |
| mixture | prose × 1 | 32 | 320 | 41792 | 3840 | 11434.5 | 0.140 | 2.313 | 1.084 | 3.833 |
| mixture | prose × 2 | 32 | 320 | 41792 | 3840 | 11428 | 0.141 | 2.304 | 1.077 | 3.824 |
| mixture | broad × 1 | 32 | 320 | 41792 | 3840 | 9667 | 0.140 | 1.625 | 1.429 | 1.868 |
| mixture | broad × 2 | 32 | 320 | 41792 | 3840 | 9745 | 0.140 | 1.617 | 1.388 | 1.901 |
