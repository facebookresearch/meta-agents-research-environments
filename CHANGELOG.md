# Changelog

## 1.3.0 (unreleased)

**Scores change**: `are-benchmark` now parses every judge verdict. Results from 1.2.0 and earlier under-count — re-run them before comparing with 1.3.0 or with the paper.

**Scores change (gaia2-cli, OpenClaw)**: agent shell commands now see the scenario's simulated date (#112), and a notification that arrives while the agent works no longer ends its turn (#121). Re-run OpenClaw baselines before comparing them with earlier runs, especially on Time and date-relative tasks.

### Fixed
- Judge: `[[True]]`/`[[False]]` verdicts were never parsed — the LLM engines lowercase `True`/`False` in every reply — so the sanity, signature, tone and cab checkers rejected valid answers, emails, messages and rides. Unparsable verdicts now log a warning (#29, #124). Thanks @rudycelekli, @tshu-w, @sacrusha and @bhavishya-pohani.
- Benchmark stats: a crashed run is reported as an exception run instead of a validated failure, and stays out of the success rate (#21, #125).
- `are-gui` crashed on import after `pip install "meta-agents-research-environments[gui]"` (graphql-core 3.3 with strawberry-graphql 0.275).
- Remote filesystem accesses are cached: no more Hugging Face 429s when loading `gaia2_filesystem` (#19, #24).
- Email app: off-by-one in `total_returned_emails` (#30).
- Cached filesystem: race condition on concurrent access to the same file.
- README and quickstart: `--hf-split`, not `--hf_split` (#15).
- `--provider local` works with any model name. Point `--endpoint` at the server's OpenAI-compatible base URL, `/v1` included (#8).
- `--endpoint` is forwarded to the providers routed through Hugging Face, `openai` included (#11, #128).
- An unresolvable placeholder no longer drops the event's remaining arguments (#127).
- MCP tools marked `readOnlyHint: false` are recorded as write events, so validation sees them (#120).
- gaia2-cli: a failed judge LLM call is reported as an error — out of the pass rate and re-run by `--retry` — instead of a FAIL (#130).
- gaia2-cli: the trace viewer no longer drops a scenario whose LLM reply has `usage: null` (#119, #126).
- gaia2-cli (OpenClaw): agent shell commands ran outside the fake clock, so `date` printed the real date instead of the scenario's (#112).
- gaia2-cli (OpenClaw): a notification that arrived while the agent was working closed its turn within a second, so what the agent did next went ungraded (#121).

Thanks @callanwu, @johnh2o2, @rudycelekli, @vishalhabib99 and @xiao98.

### Added
- `are-benchmark` checks that the agent and judge models answer before any scenario runs, and names the one that doesn't (#20).
- gaia2-cli: `[judge].temperature`, for judge models that reject the default of 0 (#129).
- gaia2-cli: `GAIA2_ADAPTER_BIND_HOST` sets the adapter's bind address, for host-networked launchers (#111).
- gaia2-cli (OpenClaw): `GAIA2_OPENCLAW_FORWARD_REASONING=0` keeps model reasoning out of OpenClaw's context (#113).

### Security
- gaia2-cli: tools run through `gaia2-exec` no longer inherit the agent's environment, so the agent can't point them at the oracle scenario or run its own code as the harness. eventd's logs, judgments and verdict are out of the agent's reach (#114).
- gaia2-cli (OpenClaw): the judge's and the harness's code is no longer readable by the agent (#122).
- gaia2-cli: the Files app resolves symlinks before checking that a path stays inside its store (#123).
- Dependencies with known advisories bumped: litellm 1.113.1, pillow 13.0.0, datasets 5.0.1, fsspec 2026.6.0, huggingface-hub 1.13.0, mcp 1.30.0, pydantic 2.14.4, python-dotenv 1.2.4, mammoth 1.13.1, pdfminer.six 20260107.
- GUI extra: fastapi 0.166.0, starlette 1.10.0, strawberry-graphql 0.345.3, pypdf 6.21.4.
- `uv.lock` refreshed for the root project and the four gaia2-cli packages.

### Changed
- Runtime dependencies are declared as version ranges, from the tested version up to the next major one, so ARE installs alongside other packages. `uv.lock` keeps the tested versions (#33).
- Requires Python 3.11 or later: 3.10 reached end of life in October 2026, and pillow 13 needs 3.11.
- CI runs the Python, TypeScript and docs checks on pull requests, forks included.
