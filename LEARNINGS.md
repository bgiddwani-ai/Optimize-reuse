# RE-USE conversion findings

The model combines convolutional encoder/decoder modules with bidirectional
time/frequency Mamba blocks. The measured implementation converts the former to
TensorRT and keeps the original selective-scan CUDA implementation. Engine layer
reports prove which tactics use BF16; a builder precision flag alone does not.
The permission-based and explicit-export candidates widened most convolutions
to FP32. The explicit decoder retained some BF16 tensor-core convolution tactics.
`reports/engine_precision.json` distinguishes inspector formats and tactic names;
BF16 activation exports should not be described as an all-BF16 engine.
The strict follow-up used `OBEY_PRECISION_CONSTRAINTS` and BF16 convolution
requirements. It produced inspected BF16 tactics for all recognized convolution
entries and passed all 72 local quality checks plus its C1/C32 serving checks.
Its 16 kHz, five-second local RTFx improved to 11.23, while its aggregate across
all shapes remained below the permissive explicit-export candidate. Keep those
shape-dependent findings separate when choosing a precision or speed policy.

FP16 eager autocast produced nonfinite audio on this checkpoint/runtime, so it
was rejected before engine conversion. BF16 retained finite outputs and passed
the paired waveform and clean-reference gates. This finding is specific to the
pinned model and recorded runtime; it does not establish that every possible
FP16 implementation must fail.

Instance normalization depends on each example's full time/frequency extent.
Padding unlike lengths into one batch can change the model output. Requests use
exact lengths, and the server groups compatible shapes without time padding.
Normalization statistics and affine operations remain FP32 in the explicit
BF16 convolution candidate.

A single profile spanning maximum batch, frequency, and duration created an
unnecessarily large joint memory envelope on the target GPU. Separate profiles
cover batch one across the rate/duration envelope and batches up to eight for
the smaller serving shape. Build on the target GPU, retain inspector metadata,
and check actual GPU memory rather than PyTorch allocation counters alone.

CUDA graphs require a stable exact shape and memory addresses. The optional
cache retains one shape to bound memory use. Graph capture is excluded from
steady-state timing. Graphs did not improve the representative 16 kHz,
five-second local workload enough to justify enabling them by default.
They did help the short 8 kHz, one-second case: the explicit BF16 hybrid reached
14.67 RTFx with graphs versus 8.41 without, with bitwise-equal saved outputs.
This is a combined backend/graph result; a native BF16 graph control was not
measured. Choose graph caching for a demonstrated exact-shape traffic pattern.

Eager BF16 must be compared alongside strict FP32 and TensorRT BF16. The local
16 kHz, five-second TensorRT candidates improved on FP32 but remained slower
than eager BF16. Precision gains and backend gains are separate findings. The
selected TensorRT variant is the fastest quality-passing TensorRT candidate by
aggregate local RTFx, rather than a claim that it beats every native backend.

Triton concurrency is not execution batch size. The reports subtract cumulative
batch counters before/after each load point and preserve the resulting
histograms. Queue-inclusive client latency and aggregate throughput are separate
from local batch-one latency. Three finite trials with 64 requests each are a
bounded load experiment, not a long-running production capacity test.

The qualification set contains four held-out English speakers with seeded white
noise. It tests paired conversion deltas across 8/16/48 kHz and 1/5/10 seconds.
The source is 16 kHz, so a 48 kHz resampled clip cannot demonstrate restoration
of native full-band content. Broader domain quality needs additional data.
