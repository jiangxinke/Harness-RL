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
