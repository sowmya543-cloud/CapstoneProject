# Prism LLM Gateway & Semantic Cache

An OpenAI-compatible LLM control plane built with **FastAPI** and **Uvicorn** featuring per-tenant virtual key authentication, model allowlists, atomic sliding-window rate limiting, monthly USD budget enforcement, multi-signal difficulty routing (`fast` vs. `smart` under `auto`), automatic provider failover, Server-Sent Events (`SSE`) streaming, a pure-Python tenant-isolated semantic cache, and an embedded **Ops Console** UI.

---

## Key Architecture Highlights

* **Multi-Tenant Governance & Budget Guardrails:** Validates virtual keys (`401`), enforces per-key model allowlists (`403`), caps monthly USD spend (`402`), and tracks live usage and request logs.
* **Race-Free Concurrency Control:** Uses an `asyncio.Lock` around sliding 60-second RPM windows so concurrent bursts never over-admit past configured limits (`429`).
* **Pure-Python Semantic Cache (`src/semantic_cache.py`):** Blends normalized word unigrams and character n-grams via cosine similarity with SQLite persistence (`aiosqlite`), per-tenant isolation, TTL expiry, and temperature guardrails. Designed without compiled C-extension ML libraries (`numpy` / `scikit-learn`) so it runs cleanly in locked-down enterprise or Windows Device Guard / Application Control environments.
* **Signal-Driven Difficulty Router (`src/router.py`):** `DifficultyRouter` evaluates reasoning verbs, formal complexity expressions (such as `P != NP`), code/math patterns, multi-turn/multi-constraint structure, and trivial-lookup dampeners to route `auto` requests to `fast` or `smart` tiers.
* **Resilience & Streaming:** Supports automatic failover from a primary provider to a secondary provider and unbuffered `SSE` streaming ending with `[DONE]`.
* **Ops Console UI (`/`):** Browser dashboard for inspecting tenant telemetry, cache hit rates, request logs, and provider health controls.

---

## Project Structure

```text
prism-capstone/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
├── data/
│   └── gateway_config.sample.json
├── scripts/
│   ├── smoke_test.py
│   ├── load_test.py
│   └── eval_router.py
├── src/
│   ├── main.py
│   ├── router.py
│   └── semantic_cache.py
└── tests/
    └── test_core.py
```

---

## Running with Docker

### Option A: Docker Compose (Recommended)

1. Optionally create a `.env` file in the project root with your upstream keys:
   ```env
   OPENAI_API_KEY=your_openai_key_here
   ANTHROPIC_API_KEY=your_anthropic_key_here
   ```
2. Build and start the gateway:
   ```bash
   docker compose up --build -d
   ```
3. View live logs:
   ```bash
   docker compose logs -f prism-gateway
   ```
4. Open the **Ops Console** in your browser:
   ```text
   [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
   ```
5. Stop and remove the container (preserving the `prism_data` volume):
   ```bash
   docker compose down
   ```

### Option B: Standalone Docker CLI

```bash
docker build -t prism-llm-gateway:latest .
docker run -d --name prism-gateway -p 8000:8000 -v prism_data:/app/data prism-llm-gateway:latest
```

---

## Local Run (Without Docker)

1. Start the FastAPI server:
   ```bash
   python -m uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
   ```
2. Open **`http://127.0.0.1:8000/`** for the Ops Console UI or **`http://127.0.0.1:8000/docs`** for interactive OpenAPI documentation.

---

## API Usage Example

Send a chat completion request through `/v1/chat/completions`:

```bash
curl.exe -i -X POST [http://127.0.0.1:8000/v1/chat/completions](http://127.0.0.1:8000/v1/chat/completions) ^
  -H "Authorization: Bearer sk-prism-demo-alpha" ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of Japan?\"}]}"
```

On a subsequent identical or paraphrased request within the TTL window for the same tenant key, the gateway serves the response from the semantic cache (`x-prism-cache: HIT`) at `$0.00` model cost.

---

## Verification & Testing

With the gateway running (or against a local test environment):

```bash
# 1. End-to-end functional smoke tests (9 checks)
python scripts/smoke_test.py

# 2. Concurrent burst load test (25 requests vs. 5 RPM limit -> 5 admitted, 20 rate-limited)
python scripts/load_test.py

# 3. Router evaluation benchmark
set PYTHONPATH=.
python scripts/eval_router.py

# 4. Unit tests
set PYTHONPATH=.
python -m pytest -v
```

---

## Cloud & VPS Hosting Notes

Because Prism maintains SQLite state (`prism_gateway.db`) and in-memory concurrency/rate-limit windows, deploy it on a **persistent container or VM platform** rather than stateless serverless functions:

* **Render / Railway / Fly.io:** Deploy using the included `Dockerfile`, bind Uvicorn to `0.0.0.0` and `$PORT`, and attach a persistent volume for SQLite state across restarts.
* **VPS (DigitalOcean, Hetzner, Oracle Cloud):** Run `docker compose up --build -d` behind Nginx or Caddy with HTTPS termination.