"""Prometheus metrics for the scoring API."""

from prometheus_client import Counter, Histogram

# Normal requests take a few milliseconds and the Redis timeout is 50 ms, so
# the buckets are dense in that range.
LATENCY = Histogram(
    "fraudrt_score_latency_seconds",
    "Time spent handling a /score request",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
# The buckets include the review and block thresholds from the config.
SCORE = Histogram(
    "fraudrt_score",
    "Model score",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.25, 0.47, 0.75, 1.0),
)
DECISIONS = Counter("fraudrt_decisions_total", "Decisions returned", ["decision"])
FALLBACKS = Counter("fraudrt_fallbacks_total", "Fallbacks used", ["type"])

# Create every series at zero, so a dashboard can tell "none yet" from "missing".
for decision in ("allow", "review", "block"):
    DECISIONS.labels(decision)
for kind in ("features", "model"):
    FALLBACKS.labels(kind)
