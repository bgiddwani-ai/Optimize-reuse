# L40S offline findings

- For the measured varied-length job, BF16 eager batch one improves job RTFx
  from 16.59 to 20.79 including setup, IO and WAV export after imports.
- Repeated exact shapes can amortize full-audio CUDA graph capture and cuDNN
  autotuning. The selected policy uses batch two plus the fused join at one
  second, and batch one without the join at five/ten seconds.
- Preserve FP32 STFT, normalization and synthesis, and compare paired outputs
  against strict FP32 with TF32 disabled. Signed PESQ/STOI deltas accompany RTFx.
- Group by exact sample count. Temporal padding changes InstanceNorm statistics.
  Mostly unique lengths therefore limit batching opportunities.
- Compare the same timing scope. Steady-state throughput excludes capture/setup;
  the varied-length job includes setup and exports. HTTP latency includes queueing.

See the [measured comparison](reports/offline-l40s/REPORT.md) and
[reproduction steps](docs/OFFLINE.md) for settings and evidence.
