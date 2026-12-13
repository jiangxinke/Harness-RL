# Tool observation timing

The native task executor records a monotonic capture time through its existing
step observer. Parent polling forwards that time as `message_observed_at`,
separately from the lifecycle event's `occurred_at` delivery timestamp. Captured
messages retain their original payload and deduplication behavior.

The training tool observer uses matching capture times for request-to-result
spans. These spans include dispatch and graph scheduling; they are not exact
tool execution durations. Tools returned in one graph update share a capture
boundary, so per-tool completion precision is limited by that update.

Missing, invalid, or reversed capture times produce unknown durations. Historical
events without the capture field retain their parent-delivery timing semantics.
Snapshots name the timing source; mixed clocks cannot form a call duration or an
aggregate occupied span. Timing
observation does not execute tools or modify rewards, token masks, or gradients.

Store all actual observations and run evidence outside the worktree. Compare the
same task budget and report the timestamp source and observation boundary.

Native SP delegate producers also attach the executor capture clock to step
events. Their UTC timestamps remain available for event chronology; elapsed
tool spans use monotonic capture times in the same process. This prevents wall
clock corrections from changing measured spans and does not change tool calls.
