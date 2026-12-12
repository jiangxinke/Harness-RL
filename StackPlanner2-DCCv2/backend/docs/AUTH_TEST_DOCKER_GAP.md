# Docker authentication validation requirements

This document lists container-runtime checks from
[AUTH_TEST_PLAN.md](AUTH_TEST_PLAN.md). Run them with a Docker engine and the
services defined by `docker/docker-compose.yaml`. Record actual environments,
results and logs privately; this checklist makes no release-validation claim.

## Container-specific cases

| Case | Title | What it covers | Why not run |
|---|---|---|---|
| TC-DOCKER-01 | `deerflow.db` volume persistence | Verify the `DEER_FLOW_HOME` bind mount survives container restart | needs `docker compose up` |
| TC-DOCKER-02 | Session persistence across container restart | `AUTH_JWT_SECRET` env var keeps cookies valid after `docker compose down && up` | needs `docker compose down/up` |
| TC-DOCKER-03 | Per-worker rate limiter divergence | Confirms in-process `_login_attempts` dict doesn't share state across `gunicorn` workers (4 by default in the compose file); known limitation, documented | needs multi-worker container |
| TC-DOCKER-04 | IM channels use internal Gateway auth | Verify Feishu/Slack/Telegram dispatchers attach the process-local internal auth header plus CSRF cookie/header when calling Gateway-compatible LangGraph APIs | needs `docker logs` |
| TC-DOCKER-05 | Reset credentials surfacing | Verify `reset_admin` writes a 0600 credential file in `DEER_FLOW_HOME`, logs no plaintext credentials, and exposes the file through the intended bind mount | needs container + host volume |
| TC-DOCKER-06 | Docker deploy uses Gateway embedded runtime | `./scripts/deploy.sh` produces a Gateway + frontend + nginx topology (no `langgraph` container); same auth flow as local `make dev` | needs `docker compose up` |

## Related non-Docker coverage

The following checks cover related authentication contracts. They do not replace
verification of container mounts, worker boundaries or restart behavior:

| Docker case | Auth behavior covered by |
|---|---|
| TC-DOCKER-01 (volume persistence) | TC-REENT-01 checks that the administrator row survives Gateway restart; separately verify container volume persistence |
| TC-DOCKER-02 (session persistence) | TC-API-02/03/06 and TC-REENT-04 cover cookie/JWT behavior; separately verify stable secrets across container recreation |
| TC-DOCKER-03 (per-worker rate limit) | TC-GW-04 + TC-REENT-09 (single-worker rate limit + 5min expiry). The cross-worker divergence is an architectural property of the in-memory dict; no auth code path differs |
| TC-DOCKER-04 (IM channels use internal auth) | Code-level: `app/channels/manager.py` creates the `langgraph_sdk` client with `create_internal_auth_headers()` plus CSRF cookie/header, so channel workers do not rely on browser cookies |
| TC-DOCKER-05 (credential surfacing) | `reset_admin` writes `.deer-flow/admin_initial_credentials.txt` with mode 0600 and logs only the path — the only Docker-unique step is whether the bind mount projects this path onto the host, which is a `docker compose` config check, not a runtime behavior change |
| TC-DOCKER-06 (Gateway embedded runtime container) | TC-GW-01..05 and Gateway authentication cases cover the application flow; separately exercise the deployed container stack |

## Reproduction prerequisites

Run the test-plan section in an isolated environment with Docker available.
Check the following prerequisites first:

```bash
# Required on the host
docker --version           # >=24.x
docker compose version     # plugin >=2.x

# Required env var (otherwise sessions reset on every container restart)
echo "AUTH_JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  >> .env

# Optional: pin DEER_FLOW_HOME to a stable host path
echo "DEER_FLOW_HOME=$HOME/deer-flow-data" >> .env
```

Then run TC-DOCKER-01..06 from the test plan as written.

## Acceptance boundary

Container acceptance requires the container-specific cases above. Passing a
related non-Docker test does not establish bind-mount persistence, cross-worker
rate limiting or container restart behavior. For TC-DOCKER-05, inspect the
credential file and its permissions; do not search logs for plaintext passwords.
