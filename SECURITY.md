# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Report vulnerabilities privately via GitHub Security Advisories (`Security -> Advisories -> Report a vulnerability`) once the repository is public, or contact the repository maintainers directly.

## Deployment Security Model

Please review these safeguards before exposing Alicization beyond `localhost`:

1. **Loopback & Host allowlist by default**: `scripts/deploy_standalone.sh` and `scripts/deploy_rtx5090.sh` bind `HOST=127.0.0.1` by default, and `/api/*`, `/info`, `/ws`, and web routes enforce same-origin checks plus a `Host` allowlist (`127.0.0.1`, `localhost`, `[::1]`) to prevent cross-site data reads and DNS rebinding.
2. **Choose Local-only OR Cloudflare Named Tunnel for remote HTTPS**:
   - **Local only**: keep `HOST=127.0.0.1` and open `http://127.0.0.1:18880` directly (or via `ssh -L 18880:127.0.0.1:18880 <host>`).
   - **Remote HTTPS (Cloudflare Named Tunnel)**: keep `HOST=127.0.0.1`, set a strong random `ALICIZATION_ACCESS_PASSWORD` (e.g. `openssl rand -base64 24`), set `ALICIZATION_ALLOWED_HOSTS=alice.example.com` in `.env`, and forward via a Cloudflare **Named Tunnel** (`cloudflared`) with a minimal path allowlist and `http_status:404` catch-all. Never expose `0.0.0.0` without authentication or commit tunnel credentials / personal domains to Git.
3. **ACP background agents & tool execution**: `deploy_v28_proactive_companion_acp.yaml` enables background agent delegation (`DESK_AGENT_CWD`). Run ACP profiles inside an isolated working directory or container, keep `HOST=127.0.0.1` (or enforce strong authentication), and never run the server as an unrestricted privileged account on an exposed host.
4. **Secrets hygiene**: Store API keys (`HF_TOKEN`, optional `DEEPSEEK_API_KEY`) strictly in `.env` (git-ignored) and never commit `.env` or session audio/memory exports (`./deploy/data/`) to version control.
5. **Local data privacy**: Long-term memory SQLite databases (`./deploy/data/memory/`), proactive state (`./deploy/data/proactive/`), and session logs stay strictly on your local machine unless you explicitly configure a cloud LLM API brain.
