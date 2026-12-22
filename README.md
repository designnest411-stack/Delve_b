# Delve API

## Setup

Use a fresh Python 3.11 or 3.12 environment. From this directory on Windows run the following in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`, then run the same pip commands. If an older environment exists, choose a new directory. The API uses ONNX Runtime and the MiniLM tokenizer directly. The first embedding request downloads checksum-verified model files into the service user's cache. The container downloads them during build.

### Database and storage

Apply the SQL files in [supabase/migrations](supabase/migrations) in numerical order, once per project. A new installation needs all six. For an existing installation at 004, back up the database, drain the old service and apply 005 then 006 before starting this version. Verify the private `delve-documents` bucket and pgvector support. Use the same project for Auth, the Data API and Storage.

### Settings

Use [.env.example](.env.example) as the starting point. Keep server secrets outside Git and client builds.

- Set `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`. Leave `SUPABASE_JWT_SECRET` blank for asymmetric signing keys. Only legacy HS256 deployments need that secret.
- Set `WS_TICKET_SECRET` to an independent random secret shared by all workers. Generate one privately with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
- Set `GEMINI_API_KEY`. The default order is `gemini-3.1-flash-lite` followed by `gemini-3.5-flash-lite`. Override it with `GEMINI_PRIMARY_MODEL` and a comma-separated `GEMINI_FALLBACK_MODELS`. An explicitly blank fallback list disables rotation. Check the deployed environment for older blank overrides. Model requests, including retries and startup validation, can incur charges. Tavily is optional.
- Set `FRONTEND_ORIGINS` to comma-separated exact origins without a trailing slash. The example allows localhost and 127.0.0.1 on port 5173. Use your HTTPS origins and `APP_ENVIRONMENT=production` in production.

Run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The API process answers `GET /health`. The readiness check at `GET /ready` requires a successful database recovery check and initial model validation. It can return 503 during startup. It does not test every search provider or the storage bucket.

## Gemini rate limits

Startup checks and research calls share one scheduler per API process. Each default model gets at most one request every four seconds (15 RPM). When the primary is busy the client uses the first ready fallback. If both are busy it waits for the next opening. HTTP 429 puts that model on cooldown for 60 seconds. When all configured models are unavailable the request fails without looping. Each attempt counts toward the research job's call limit.

Compare the settings in `app/core/llm_client.py` with [AI Studio rate limits](https://aistudio.google.com/rate-limit). Other models default to 5 RPM. Multiple processes or apps sharing one project can still reach project limits. Daily and token quotas are enforced by Google.

## Jobs and stored data

The default limits allow two simultaneous jobs and 15 starts per account over 24 hours. Retry and resume count as starts. A job allows 30 model requests by default. The four-request concurrency limit applies per API process. Worker heartbeats run every 20 seconds. The recovery task checks every 45 seconds for jobs stale for three minutes. Interrupted jobs can be retried or resumed from a completed stage through `POST /research/{id}/resume`.

Use the Supabase access token as a bearer token. For progress, request `POST /research/{id}/ws-ticket`, open `/ws/{id}` and send the ticket as the first text frame within five seconds. Tickets expire after 60 seconds and work once. Session detail remains authoritative across workers.

Uploaded PDFs are stored separately from research sessions. Default limits are 20 PDFs per account, 20 MiB, 100 pages and 5 MiB of extracted text per PDF. Scanned images require prior OCR. Detaching removes a PDF from the current selection. `DELETE /upload/documents/{id}` removes the indexed passages and stored file, and clears affected checkpoints. Active research must finish or be cancelled first. Failed cleanup is retried. Uploads stuck in processing for an hour are marked for cleanup. Saved documents and completed manuscripts remain until deleted separately. Old exports, backups and legacy SQLite files require separate retention management.

## Tests

```sh
python -m unittest discover -s tests -v
python -m pip check
```

To test all migrations without cloud credentials, install `@electric-sql/pglite@0.6.3` and `@electric-sql/pglite-pgvector@0.1.3` under a temporary npm prefix. Set `NODE_PATH` to that prefix's `node_modules` and run `node tests/migrations.cjs`. It uses an in-memory database with simulated Supabase roles, Auth and Storage tables.

`python test_all_services.py` is an optional **live** diagnostic. It sends provider requests and checks database tables and the bucket. Use staging credentials. It exits unsuccessfully if a required check fails.

Regenerate the lock from the parent directory with `uv pip compile backend/requirements.in --universal --python-version 3.11 --only-binary :all: --no-annotate -o backend/requirements.txt`. Test the result in a clean environment. The Docker entry point uses `PORT` with a default of 10000.
