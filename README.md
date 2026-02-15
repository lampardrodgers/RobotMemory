# Memory Agent MVP

Telegram-first AI agent memory server with:

- Progressive disclosure recall (`L0-L4`)
- Selective memory write (high-value only)
- Selective forgetting + reinforcement
- Automatic and manual compression
- Codex CLI adapter (`codex login` main path + `API key` fallback)
- Persona profile with web import and continuous adaptation

## 1) Run

```bash
cd /Users/misakamikoto/Downloads/AI/codex/memory
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

## 2) Environment

```bash
export TELEGRAM_BOT_TOKEN=...
export LLM_PROVIDER=codex_cli
export CODEX_BIN=codex
export CODEX_REASONING_EFFORT=high
export DEFAULT_MODEL=gpt-5-codex
export MODEL_CONTEXT_WINDOW=128000
```

Codex login on the server:

```bash
codex login --device-auth
codex login status
```

Fallback API key (optional):

```bash
export OPENAI_API_KEY=...
```

## 3) Telegram commands

- `/newchat`
- `/usage`
- `/threshold show`
- `/threshold set <soft|medium|hard|emergency> <value> <global|chat>`
- `/compress now <chat|user|household> [soft|full]`
- `/compress run <daily|weekly|monthly|yearly> <user|household>`
- `/compress policy`
- `/codex status`
- `/codex login`
- `/apikey set <key>`
- `/model set <provider:model>`
- `/persona view`
- `/persona set traits=a,b style=concise catchphrases=x,y`
- `/persona import <query|url>`
- `/persona adapt <manual|light_auto|full_auto>`
- `/persona review list|approve <id>|reject <id>`
- `/memory list [limit]`
- `/memory reinforce <id> [amount]`
- `/memory forget <id>`

Every normal chat reply appends usage tail:

```text
TOKENS in 1320 | out 410 | mem 520 | total 2250/128000 | compress medium
```

## 4) Compression behavior

### Trigger modes

- Threshold-triggered inside session:
  - soft: `>= 35%` of input budget
  - medium: `>= 55%`
  - hard: `>= 75%`
  - emergency: `>= 85%`
- Boundary-triggered: `/newchat` compresses previous session
- Scheduled: daily/weekly/monthly/yearly background scheduler
- Manual: `/compress now ...`

### What gets stored

- High-value memory facts only (preference, commitment, stable personal info, persona constraints)
- Raw long history is dropped after compression
- Compressed digest + structured memory nodes are retained

## 5) HTTP endpoints

- `POST /v1/chat/respond`
- `POST /v1/memory/recall`
- `POST /v1/memory/ingest`
- `POST /v1/memory/reinforce`
- `DELETE /v1/memory/{id}`
- `POST /v1/memory/compress`
- `POST /v1/thresholds`
- `GET /v1/thresholds/{household_id}`
- `PUT /v1/persona/profile`
- `GET /v1/persona/profile/{household_id}/{subject_id}`
- `POST /v1/persona/import`
- `GET /v1/auth/codex/status`
- `POST /telegram/webhook`
- `POST /v1/tasks/run-scheduler`

## 6) Run tests

```bash
cd /Users/misakamikoto/Downloads/AI/codex/memory
python3 -m unittest discover -s tests -v
```
