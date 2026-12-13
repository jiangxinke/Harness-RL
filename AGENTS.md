# Repository instructions

This repository is public. Apply docs/publication_privacy.md to all branches
and delegated work.

Before every push, review the complete tracked tree, staged changes, and commit
message with the privacy checker and manual inspection. Keep deployment-specific
denylists and all actual run evidence outside the worktree.

Never publish real deployment identifiers, credentials, private data, logs,
hardware allocation, resource usage, or cluster details in any file or message.
Use relative paths, placeholders, and synthetic fixtures. Preserve generic
multi-node functionality.

If sensitive content has already been published, back up evidence privately and
correct the current tree through ordinary new commits. Do not rewrite history,
force-push, delete remote branches, or reproduce historical sensitive values.

Prepare effective actor and critic arguments once before model allocation.
When driver checkpoint saving is enabled, reject canonical save-directory
collisions between roles. Keep shared initial loads, disabled saving and
explicitly separate role directories compatible; do not infer role from iteration.

Preserve health-monitor thread ownership when bounded shutdown waits expire.
Keep stopping monitors disabled and prevent overlapping restarts. Ignore health
failures observed after stop is requested, while retaining the existing pause
policy. Use finite CPU checks for delayed completion; a wait timeout does not
establish that remote work has exited.
