# Public repository privacy

All branches of this repository are public. Store actual run evidence in a
private directory outside the Git worktree.

Do not publish deployment paths, account names, hosts, IP addresses, service
ports, credentials, private datasets, raw logs, hardware allocation, resource
usage, cluster topology, or environment identifiers. This applies to source,
tests, configurations, documentation, commit messages, and pull requests.

Keep public examples portable: use relative paths, placeholder variables, and
synthetic fixtures. Generic multi-node functionality and configurable topology
remain supported; examples must not describe a real deployment.

## Before each push

Review the complete tracked tree, the staged content, and the proposed commit
message. Run the lightweight privacy checker and supply a private denylist for
deployment-specific identifiers. Keep that denylist outside the repository.

```bash
python scripts/check_public_privacy.py --denylist-file "$PRIVATE_DENYLIST"
python scripts/check_public_privacy.py --staged \
  --denylist-file "$PRIVATE_DENYLIST" --commit-message-file "$PRIVATE_COMMIT_MESSAGE"
```

The external denylist format is `{"terms": ["literal identifier", ...]}`.
The checker returns zero for a pass, one for findings, and two for invalid
configuration or a scan failure. No exit code replaces manual review.

Some upstream examples and security tests intentionally contain generic paths,
addresses, or credential-shaped fixture values. After inspecting each line,
an external `--review-file` may approve only `absolute-user-path`,
`real-ip-address`, or `credential-assignment-candidate` findings. Its format is
`{"reviews": [{"path": "relative/file", "line": 1, "category": "real-ip-address", "line_sha256": "<SHA256>"}]}`.
The digest covers the exact line bytes without CR/LF. A changed or unused
approval fails the check; use a review file for the selected tree or index.
Known token formats, private-key markers, runtime artifacts, and private denylist
matches cannot be approved this way. Keep review files and matched content private.

The checker reports file locations and categories without printing matched
content. Treat it as an aid to manual review: measurements, private data, and
context-dependent disclosures cannot all be recognized by pattern matching.

Inspect generated artifacts, filenames, binary files, submodules, and symlinks
as well as text. Do not commit private run records, models, datasets, environment
files, credentials, or copies of the private denylist.

If any check finds a possible disclosure, pause publication, preserve the
necessary evidence privately, remove or sanitize the current content, and
repeat the checks. Do not reproduce a real match in rules, tests, public
reports, or commit messages.

## Previously published content

Correct current branches with ordinary new commits after privacy review.
Do not rewrite history, force-push, delete remote branches, or publicly reproduce
historical sensitive content. Record historical residue and suspected
credentials privately by category and scope. A current-tree fix does not remove
content from Git history or remote caches.

## Sharing validation

Public validation documentation describes reproducible procedures and evidence
boundaries. Actual commands, results, timings, resource measurements, logs, and
deployment inventories stay private. Use sanitized examples when explaining a
bug or a test; unknown outcomes remain unknown.
