# Gaia2 Runner

The runner is the host-side entrypoint for Gaia2 evals. It launches containers,
passes agent and judge configuration, collects artifacts, and regenerates the
trace viewer while runs are still in progress.

If you only want to use this repository as a benchmark harness, this is the
piece you will interact with most.

If you need Gaia2 context first, see the
[`Gaia2 evaluation guide`](../../docs/user_guide/gaia2_evaluation.rst) for the
benchmark structure and the
[`scenario foundations`](../../docs/foundations/scenarios.rst) for how
scenarios are built and validated.

## Architecture

```text
TOML config / scenario path / dataset source
                  |
                  v
           gaia2-runner CLI
   - resolves target scenarios
   - loads .env if present
   - chooses image / provider / judge config
   - launches containers with podman
   - mirrors optional host proxy / CA settings
   - writes run_config.json and results.jsonl
                  |
                  v
         per-scenario artifact dirs
   - result.json
   - daemon_status.json
   - events.jsonl
   - trace.jsonl
   - trace.html
                  |
                  v
      view / serve regenerate index.html
```

The runner treats each container as the same abstract backend: send the initial
task over `/notify`, poll `/messages` or `/status`, and then collect artifacts
after completion.

If `gaia2-eventd` cannot run the scenario (for example its judge fails to
load), it stops with `"status": "error"` and the reason in an `"error"` field
of `daemon_status.json`. The runner reports such a scenario as an error with
that reason (`Daemon error: gaia2-eventd setup failed: …`) as soon as it reads
the status, instead of waiting out the activity timeout. An adapter that still
reports no daemon status 120 s after becoming ready is treated the same way.

## Commands

| Command | Use it for |
|---------|------------|
| `run` | one scenario |
| `run-dataset` | one split, a dataset directory, or a HuggingFace dataset |
| `run-config` | repeatable launches from a TOML config |
| `serve` | live monitoring during a run |
| `view` | regenerating `index.html` after a run |

Recommended invocation:

```bash
uv run --project runner --python 3.12 gaia2-runner --help
```

## Dataset

The benchmark scenarios are hosted on HuggingFace at
[`meta-agents-research-environments/gaia2-cli`](https://huggingface.co/datasets/meta-agents-research-environments/gaia2-cli).
The runner downloads and caches them automatically when you use
`--dataset meta-agents-research-environments/gaia2-cli` or set
`dataset = "meta-agents-research-environments/gaia2-cli"` in a TOML config.
No manual export is required for normal runner usage.

`HF_TOKEN` is optional for the public dataset, but recommended if you want to
avoid anonymous-download throttling or rate limits.

If you still want local scenario JSON files for inspection, use the included
download script:

```bash
python scripts/export_hf_to_json.py --splits adaptability --dest ./my_dataset
export GAIA2_DATASET_DIR="$(pwd)/my_dataset"
```

Available splits: `adaptability`, `ambiguity`, `execution`, `search`, `time`.

## Quick Start

Recommended first path: run a shipped config against the public Hugging Face
dataset.

```bash
uv run --project runner --python 3.12 gaia2-runner run-config \
    --config runner/examples/quickstart_hermes.toml
```

Retry only infrastructure errors from an existing config output directory:

```bash
uv run --project runner --python 3.12 gaia2-runner run-config \
    --config runner/examples/quickstart_hermes.toml \
    --retry
```

`--retry` reruns only errored scenarios such as startup failures or timeouts.
It does not rerun scenarios that completed and received a benchmark failure.

The easiest first configs are `runner/examples/quickstart_hermes.toml` and
`runner/examples/quickstart_openclaw.toml`. They use one Anthropic key for
both agent and judge. The shipped quickstart and example configs default to
Anthropic Sonnet 4.6 as the judge for operational simplicity. Separately, we
calibrated `gpt-oss-120b` with `low` reasoning as the reference judge
configuration.

If you prefer direct CLI flags, run the public Hugging Face dataset directly:

```bash
uv run --project runner --python 3.12 gaia2-runner run-dataset \
    --dataset meta-agents-research-environments/gaia2-cli \
    --splits search \
    --image localhost/gaia2-oc:latest \
    --provider anthropic \
    --model claude-opus-4-6 \
    --judge-provider anthropic \
    --judge-model claude-sonnet-4-6 \
    --concurrency 20 \
    --output-dir /tmp/gaia2_search
```

Run from a local directory:

```bash
export GAIA2_DATASET_DIR="$HOME/gaia2_datasets/gaia2-cli"

uv run --project runner --python 3.12 gaia2-runner run-dataset \
    --dataset "$GAIA2_DATASET_DIR/search" \
    --image localhost/gaia2-oc:latest \
    --provider anthropic \
    --model claude-opus-4-6 \
    --judge-provider anthropic \
    --judge-model claude-opus-4-6 \
    --concurrency 20 \
    --output-dir /tmp/gaia2_search \
    --output /tmp/gaia2_search/results.jsonl
```

Run one local scenario:

```bash
uv run --project runner --python 3.12 gaia2-runner run \
    --scenario /path/to/scenario.json \
    --image localhost/gaia2-oc:latest \
    --provider anthropic \
    --model claude-opus-4-6 \
    --judge-provider anthropic \
    --judge-model claude-sonnet-4-6 \
    --output-dir /tmp/gaia2_smoke
```

## Config Files

The runner config format is intentionally flat. A config has four sections:

```toml
[target]
dataset = "meta-agents-research-environments/gaia2-cli"
splits = ["search", "time"]

[agent]
image = "localhost/gaia2-oc:latest"
provider = "openai-compat"
model = "your-model"
api_key_env = "OPENAI_COMPAT_API_KEY"
base_url = "https://api.example.com/v1"
thinking = "high"

[judge]
provider = "openai-compat"
model = "your-judge-model"
api_key_env = "OPENAI_COMPAT_API_KEY"
base_url = "https://api.example.com/v1"

[run]
timeout = 900
health_timeout = 180
concurrency = 20
pass_at = 3
output_dir = "/tmp/gaia2_eval"
log_level = "INFO"
```

For a practical default judge, the shipped examples use Anthropic Sonnet 4.6.
Separately, we calibrated `gpt-oss-120b` with `low` reasoning as the reference
judge configuration.

The judge calls its model at `temperature = 0`. Some model APIs reject that
value; the judge then gets no answer and cannot reach a verdict. For such a
model, set `[judge].temperature` to a value it accepts, for example
`temperature = 1`.

Target selection supports:

- `scenario = "/path/to/scenario.json"` for one scenario
- `dataset = "org/name"` to load from HuggingFace (auto-downloads and caches)
- `dataset_root = "..."` to load from a local directory of scenario JSONs
- `language = "spa_Latn"` for datasets published with one config per language
  (e.g. `facebook/omnilingual-gaia2`); the runner loads the `{language}_{split}`
  config and caches each language separately. Only valid with `dataset`.
- Combine with `splits = "search"`, `splits = ["search", "time"]`, or `splits = "all"`.
  With `language`, `"all"` means the four translated capabilities — `execution`,
  `search`, `ambiguity`, `adaptability` — as there is no translated `time` split.
- `subset = "/path/to/subset.json"` to limit runs to a manifest
- `sequences = "/path/to/sequences.jsonl"` to chain scenarios per universe (see
  [Sequential Runs](#sequential-runs))

For dataset targets, the runner preserves split subdirectories in the output
tree automatically.

Run settings support:

- `concurrency`
- `pass_at`
- `retry`
- `timeout`
- `health_timeout`

Paths are resolved relative to the config file. Path fields also expand `~`,
`$VAR`, and `${VAR}`.

Curated examples:

- `runner/examples/quickstart_hermes.toml` — README quickstart: Hermes + direct Anthropic, public `search` split, pass@1
- `runner/examples/quickstart_openclaw.toml` — README quickstart: OpenClaw + direct Anthropic, public `search` split, pass@1
- `runner/examples/hermes_opus_gaia2_pass1.toml` — Hermes + direct Anthropic Opus 4.6, public HuggingFace dataset, pass@1
- `runner/examples/hermes_sonnet_gaia2_pass1.toml` — Hermes + direct Anthropic Sonnet 4.6, public HuggingFace dataset, pass@1
- `runner/examples/hermes_google_gaia2_pass1.toml` — Hermes + direct Google AI Studio Gemini 3.1 Pro Preview, public HuggingFace dataset, pass@1
- `runner/examples/hermes_gpt54_gaia2_pass1.toml` — Hermes + direct OpenAI GPT-5.4, public HuggingFace dataset, pass@1
- `runner/examples/openclaw_opus_gaia2_pass1.toml` — OpenClaw + direct Anthropic Opus 4.6, public HuggingFace dataset, pass@1
- `runner/examples/openclaw_sonnet_gaia2_pass1.toml` — OpenClaw + direct Anthropic Sonnet 4.6, public HuggingFace dataset, pass@1
- `runner/examples/openclaw_google_gaia2_pass1.toml` — OpenClaw + direct Google AI Studio Gemini 3.1 Pro Preview, public HuggingFace dataset, pass@1
- `runner/examples/openclaw_gpt54_gaia2_pass1.toml` — OpenClaw + direct OpenAI GPT-5.4, public HuggingFace dataset, pass@1
- `runner/examples/openclaw_qwen_omnilingual_gaia2_pass3.toml` — Omnilingual-GAIA2: the published multilingual dataset via `language`, OpenClaw + locally served Qwen3.6-27B, `gpt-oss-120b` judge on a second endpoint, multilingual judge prompts, pass@3
- `runner/examples/template_hermes_openai_compat.toml` — generic Hermes template for custom OpenAI chat-completions-compatible endpoints
- `runner/examples/template_openclaw_openai_compat.toml` — generic OpenClaw template for custom OpenAI chat-completions-compatible endpoints
- `runner/examples/openclaw_sonnet_gaia2_sequential_search.toml` / `openclaw_sonnet_gaia2_sequential_execution.toml` — sequential search / execution chains, OpenClaw + direct Anthropic Sonnet 4.6, pass@1

## Sequential Runs

Sequential runs chain the scenarios of each universe. Every scenario still runs
in a fresh container, but it starts from the agent home (OpenClaw memory and
conversation session) and the app state that the previous scenario of its chain
left behind. OpenClaw images only.

A sequence file lists one chain per line, in order:

```json
{"universe_id": "21", "cap": "execution", "scenarios": [{"scenario_id": "scenario_universe_21_2m6akl"}, ...]}
```

Two ship in `runner/sequences/`:

- `search.jsonl` — the 160 search scenarios, one chain per universe (10)
- `execution.jsonl` — 95 of the 160 execution scenarios, one chain per universe
  (10), ordered so that one scenario's writes do not break a later scenario's
  oracle

```toml
[target]
dataset = "meta-agents-research-environments/gaia2-cli"
splits = ["execution"]
sequences = "../sequences/execution.jsonl"  # relative to this config file

[agent]
image = "localhost/gaia2-oc:latest"
context_window = 64000  # optional: compact the carried conversation sooner
```

With direct flags: `run-dataset --sequences runner/sequences/execution.jsonl`,
plus `--context-window N` if needed.

- Chains run in parallel up to `concurrency`; the scenarios of a chain never do.
- `limit` keeps the first N scenarios of each chain.
- The agent home carries over after every scenario, minus the OpenClaw config
  files that hold the API key (rewritten at every start). The app state only
  advances when a scenario got a verdict, so an errored scenario leaves it
  unchanged and the chain carries on.
- `pass_at = N` replays every chain from scratch in `run_1/` … `run_N/`.
- After each judged scenario the carried state is checkpointed under
  `sequential_state/<chain>/` in the run directory. `--retry` resumes each chain
  at its first scenario without a verdict and reruns the rest of that chain.
- Results gain `universe_id` and `universe_position` (0-based) fields.

## Judge-Only Task Text

When a scenario gives the agent a user turn in another form (for example an
audio prompt behind a neutral carrier string in `content`), the judge still
has to grade against the original prompt. That text lives in a sidecar next to
the scenario file, never in the scenario itself:

```text
my_dataset/search/scenario_1.json
my_dataset/search/scenario_1.judge_context.json
```

```json
{"version": 1, "turns": {"Event-USER-a188eb04-...": {"text": "<original prompt>"}}}
```

- Keys are event ids of the scenario's USER `send_message_to_agent` events.
  Turns that are not listed keep their own `content`. No other keys are
  allowed; a malformed file, an unknown version, or an id that is not a user
  turn of that scenario fails the scenario before its container starts.
- `run-dataset` does not treat the sidecar as a scenario (it has no
  `metadata.definition.scenario_id`).
- The launcher mounts it read-only at `/var/gaia2/judge_context.staged.json`.
  The init entrypoint installs the copy gaia2-eventd reads,
  `/var/gaia2/judge_context.json` (`$GAIA2_JUDGE_CONTEXT`), owned by `gaia2`
  with mode `0600`, and refuses to start the agent if the agent user could read
  the staged mount. Keep the host file at mode `0600`; the runner refuses a
  world-readable one before launching.
- gaia2-eventd refuses a copy that is not `0600` and owned by `gaia2`, and
  stops at once with `status=error`; the run then reports
  `error: "Daemon error: Invalid judge context: ..."`. Logs, `daemon_status.json`
  and `judgments.jsonl` name paths, event ids and counts, never the text.
- `daemon_status.json` reports `judge_context_turns`. If it does not match the
  sidecar (for example an image built before this feature), the in-container
  verdict is discarded and the scenario is recorded as an error rather than
  scored against the carrier text.
- Host-side re-judging through `gaia2_core.loader.ScenarioLoader` picks the
  sidecar up automatically from next to the scenario file.

## Secrets and `.env`

The runner auto-loads `gaia2-cli/.env` by default, or a custom dotenv file via
`--env-file`.

Use `.env` for:

- provider API keys
- optional `HF_TOKEN` to reduce Hugging Face throttling or rate limits
- optional proxy settings
- optional `GAIA2_PROXY_RELAY_URL`
- optional `GAIA2_CA_BUNDLE`

Do not treat `.env` as benchmark configuration. Judge provider/model/base URL
belong in CLI flags or TOML so runs stay explicit and reproducible.

Recommended config style:

- put `api_key_env = "OPENAI_API_KEY"` in TOML
- put the actual secret in `.env`

The CLI also accepts direct `--api-key` and `--judge-api-key` flags when you
need a one-off override.

## Provider Notes

Common agent-side providers:

- `anthropic`
- `gemini`
- `openai`
- `openai-compat`
- `openai-completions`
- `google`
- `openrouter`

Use:

- `gemini` for Hermes-native Google AI Studio configs
- `openai` for OpenAI Responses-style backends
- `openai-compat` or `openai-completions` for arbitrary
  chat-completions-compatible endpoints
- `google` for OpenClaw-native Google configs

`--base-url` or `base_url = "..."` is forwarded unchanged into the runtime.

Judge settings are always separate from agent settings:

- `--judge-provider`
- `--judge-model`
- optional `--judge-base-url`
- optional `--judge-api-key`

## Monitoring Runs

Serve the viewer while a run is still active:

```bash
uv run --project runner --python 3.12 gaia2-runner serve \
    --output-dir /tmp/gaia2_eval
```

The server watches the output directory, regenerates HTML on a timer, and
serves the latest `index.html`.

For completed runs, regenerate the static viewer without launching the server:

```bash
uv run --project runner --python 3.12 gaia2-runner view \
    --output-dir /tmp/gaia2_eval
```

The trace viewer keeps raw `trace.jsonl` content intact and normalizes provider
formats at render time. Supported trace payloads are documented in
[TRACE_FORMAT.md](TRACE_FORMAT.md).

## Output Layout

Single-scenario or single-pass dataset outputs:

```text
<output-dir>/
├── index.html
├── run_config.json
├── results.jsonl              # dataset runs
└── <scenario_id>/
    ├── agent_response.txt
    ├── daemon_status.json
    ├── events.jsonl
    ├── result.json
    ├── trace.html
    ├── trace.jsonl            # when emitted by the runtime
    └── *.log
```

When `pass_at > 1`, the root contains `run_1/` through `run_N/`. Each run gets
its own `results.jsonl`, `run_config.json`, and `index.html`.

Sequential runs add `sequential_state/<chain>/<position>_<scenario_id>.tar.gz`
checkpoints to each run directory.

## Networking

The runner can forward normal host proxy settings into containers:

- `http_proxy`, `https_proxy`, `HTTP_PROXY`, `HTTPS_PROXY`
- `no_proxy`, `NO_PROXY`

Two additional host-side knobs are supported:

- `GAIA2_PROXY_RELAY_URL` to start a local relay when only the host can use the
  real outbound proxy
- `GAIA2_CA_BUNDLE` to mount a custom CA bundle into runtimes that need it
  (it must be world-readable: the in-container users cannot read anything else)

That logic lives in the runner, not the containers themselves. If you use
`podman run` directly, you need to pass equivalent env vars by hand.

The containers do protect themselves from one thing: before starting any
process, each `gaia2-init-entrypoint.sh` replaces `SSL_CERT_FILE`,
`REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` with the image's CA bundle, and
unsets `SSL_CERT_DIR` and `NODE_EXTRA_CA_CERTS`, when they name a missing
path or a bundle the `gaia2` and `agent` users cannot read. Launchers that pass the host
environment through (apptainer, for one) otherwise hand the container
host-only paths on which httpx (and with it the litellm judge), requests and
curl all fail.
