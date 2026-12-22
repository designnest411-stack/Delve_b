# Delve API

This repository powers the Render API. The [browser client](https://github.com/designnest411-stack/Delve_f) deploys separately to Vercel. Changes to Gemini settings or request scheduling take effect on the API and do not require a client rebuild.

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

Run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The local API schema is available at [openapi.json](http://127.0.0.1:8000/openapi.json).

### Verify a Render release

Use [render.yaml](render.yaml) when deploying from the standalone backend repository. Check the deployed commit against the `main` branch of [Delve_b](https://github.com/designnest411-stack/Delve_b).

| Endpoint | What to check |
| --- | --- |
| [GET /health](https://delve-b.onrender.com/health) | The API responds with `healthy` and the release version from [app/main.py](app/main.py). |
| [GET /ready](https://delve-b.onrender.com/ready) | HTTP 200 means the latest database recovery check succeeded and at least one configured Gemini model passed startup validation. HTTP 503 can occur during startup. |

If readiness stays at 503, check the Render logs for database recovery or model validation failures. Readiness does not test every search provider, the storage bucket or every fallback model.

## Gemini rate limits

The default configuration uses two text models. Startup checks and research calls share one scheduler per API process.

| Situation | Client behavior |
| --- | --- |
| Normal traffic | Space requests to each default model at least four seconds apart (15 RPM). Use the first ready model in configured order. If both are waiting for their next time slot, wait for the earliest slot. |
| HTTP 429 | Skip that model for 60 seconds and try the next available model. |
| HTTP 404 | Skip that model for seven days or until the API process restarts. Check the model ID and project access. |
| HTTP 500, 502, 503 or 504, or empty text | Try alternatives first. For research calls, retry each affected model at most once. |
| All models on cooldown | Fail the request without repeatedly calling the provider. |

Each research attempt, including retries and fallbacks, counts toward the job's call limit. Completed jobs record token usage separately for each responding model. Startup checks run outside the job budget.

Compare the pacing in [app/core/llm_client.py](app/core/llm_client.py) with your [AI Studio rate limits](https://aistudio.google.com/rate-limit). Other models default to 5 RPM. Multiple processes or apps sharing one project can still reach project limits. Google enforces daily and token quotas.

## Jobs and stored data

The default limits allow two simultaneous jobs and 15 starts per account over 24 hours. A job allows 30 model requests by default. The four-request concurrency limit applies per API process. Worker heartbeats run every 20 seconds. The recovery task checks every 45 seconds for jobs stale for three minutes.

For a failed or cancelled session, `POST /research/{id}/retry` starts over. The API also supports `POST /research/{id}/resume`, which continues from a saved checkpoint when one exists. Both count as new starts.

Use the Supabase access token as a bearer token. For progress, request `POST /research/{id}/ws-ticket`, open `/ws/{id}` and send the ticket as the first text frame within five seconds. Tickets expire after 60 seconds and work once. Session detail remains authoritative across workers.

Uploaded PDFs are stored separately from research sessions. Default limits are 20 PDFs per account, 20 MiB, 100 pages and 5 MiB of extracted text per PDF. Scanned images require prior OCR. Detaching removes a PDF from the current selection. `DELETE /upload/documents/{id}` removes the indexed passages and stored file, and clears affected checkpoints. Active research must finish or be cancelled first. Failed cleanup is retried. Uploads stuck in processing for an hour are marked for cleanup. Saved documents and completed manuscripts remain until deleted separately. Old exports, backups and legacy SQLite files require separate retention management.

## Exporting saved papers

Use `GET /research/{id}/paper.pdf` for PDF or `GET /research/{id}/latex` for a ZIP containing `main.tex` and `refs.bib`. Both accept `format=ieee`, `acm`, `apa` or `mla`.

For older drafts without source Markdown, the exporter resolves numbered citations against the saved bibliography before applying the requested style. This conversion leaves the stored draft unchanged. A missing source, an ambiguous key or a conflicting numbered reference can still return HTTP 422. Review the source list before relying on a legacy draft.

## Tests

```sh
python -m unittest discover -s tests -v
python -m pip check
```

To test all migrations without cloud credentials, install `@electric-sql/pglite@0.6.3` and `@electric-sql/pglite-pgvector@0.1.3` under a temporary npm prefix. Set `NODE_PATH` to that prefix's `node_modules` and run `node tests/migrations.cjs`. It uses an in-memory database with simulated Supabase roles, Auth and Storage tables.

`python test_all_services.py` is an optional **live** diagnostic. It sends provider requests and checks database tables and the bucket. Use staging credentials. It exits unsuccessfully if a required check fails.

To regenerate the dependency lock, run `uv pip compile requirements.in --universal --python-version 3.11 --only-binary :all: --no-annotate -o requirements.txt` from the directory containing [requirements.in](requirements.in). Test the result in a clean environment. The Docker entry point uses `PORT` with a default of 10000.
