"""The two measured paths: strict FP32 base and workload-specific BF16 performant."""

FIXED = {
    "reference": (1, 5, 10),
    "torch-bf16-audio-fused-tuned-b2": (1,),
    "torch-bf16-audio-tuned-b1": (5, 10),
}
VARIABLE = ("reference", "bf16-eager")
SERVING = tuple(f"{mode}-d{seconds}-c{concurrency}"
                for mode in ("fp32", "bf16-audio")
                for seconds in (1, 5) for concurrency in (1, 32))
ROOTS = {"offline": "offline-l40s", "variable": "variable-l40s", "serving": "serving-l40s"}


def configurations(kind):
    return tuple(FIXED) if kind == "offline" else VARIABLE if kind == "variable" else SERVING


def selected(kind, name, row):
    """Raw runs remain intact; only the selected duration policy enters comparisons."""
    return kind != "offline" or row["samples"] in {seconds * 16000 for seconds in FIXED[name]}
