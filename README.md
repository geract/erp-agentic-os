# agentic-os-harness

An autonomous coding agent that develops a multi-tenant ERP from the outside. It fixes bugs, adds behaviour, deletes dead code, refactors, answers questions about the codebase and commits reviewed changes. The ERP is one git repository with two components: a **Ruby on Rails 8.1 API** (Minitest) in `api/` and a **React 19 + Vite + TypeScript frontend** (vitest) in `frontend/`.

It is a harness, not a chat wrapper, and it has two engines. The default, `steps`, classifies each instruction into a *task family*. The family selects a fixed plan of steps, and each step offers only the tools that fit it. A step the model works on ends only when it calls `finish_step` and the harness accepts the evidence. A build is then judged mechanically: test summaries, linters, rule checks, a dependency graph and an independent LLM review of the diff. The model's own claim that it is done is not enough. The other engine, `skill`, runs the jerabot skill on the instruction: it is the reference the step engine is tuned against, and runs only when asked for ([Engines](#engines)). With either engine, every run is traced to [Arize Phoenix](https://phoenix.arize.com/) and recorded as an episode.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [How a run works](#how-a-run-works)
- [Task families and plans](#task-families-and-plans)
- [Tools](#tools)
- [Finish-step gates](#finish-step-gates)
- [Safety rails](#safety-rails)
- [Budgets and stop reasons](#budgets-and-stop-reasons)
- [LLM backends](#llm-backends)
- [The code graph](#the-code-graph)
- [The research agent](#the-research-agent)
- [Memory](#memory)
- [Reflection](#reflection)
- [Telemetry and prompts](#telemetry-and-prompts)
- [Evaluation](#evaluation)
- [Profiles: working on another project](#profiles-working-on-another-project)
- [Configuration reference](#configuration-reference)
- [Generated data (`var/`)](#generated-data-var)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Known gaps](#known-gaps)

---

## What it does

Given an instruction in plain language:

```text
The test suite is failing. Find the bug and fix it at the root cause.
Add a scope `recent` to Product ordered by created_at desc, with a test.
Remove the unused method Product#effective_unit_of_measure from api/app/models/product.rb.
Question: how does TenantScoped restrict a model's queries to the current organization?
Commit: record the changes in the working tree.
```

the step engine, the default, does this:

1. **Classifies** the instruction into one of six families: `bug`, `add`, `delete`, `refactor`, `question`, `commit`.
2. **Builds a plan** from the family's template, for example `reproduce → diagnose → fix → gates → report` for a bug.
3. **Recalls lessons** from earlier, similar episodes out of a pgvector store.
4. **Runs each step** as a loop of LLM rounds. Each round may make several independent tool calls. The model sees only the current step's tools.
5. **Gates every `finish_step`**, and once the build closes runs the `gates` step itself: the whole suite green after the last write, and rubocop, `self_check` and the diff review clean. On the frontend the equivalents are vitest, `tsc` and `eslint`.
6. **Replans** a red `gates` step back to `fix`, at most four times.
7. **Records the episode** to `var/episodes/episodes.jsonl`. A run that did not succeed also gets a three-line postmortem lesson, written into semantic memory and annotated on the Phoenix trace.

The ERP itself is a multi-tenant system covering inventory/WMS, point of sale, CFDI invoicing, accounting and service orders. It is **not** part of this repository. The harness points at it through `ERP_ROOT`.

---

## Architecture

```mermaid
flowchart TD
    CLI["cli.py<br/>one-shot · REPL · --resume"] -- "AGENT_ENGINE=skill" --> Skill["engine/skill.py: SkillEngine<br/>claude -p /jerabot"]
    CLI -- "default, and the REPL" --> Engine
    CLI --> Render["render.py<br/>the printed answer"]

    subgraph Engine["engine/ — Engine (loop.py), one class made of mixins"]
        Open["loop.py: _open<br/>classify · plan · resume.py · seeding.py"] --> Advance["loop.py: _advance<br/>the plan, one step at a time"]
        Advance -- "a model's step" --> Step["rounds.py: _run_step<br/>rounds of tool calls"]
        Advance -- "a harness step (AUTO)" --> Auto["reproduce.py · gatestep.py<br/>commit.py · report.py"]
        Step --> Gate["gates.py: _accept_finish<br/>FINISH_GATES, in order"]
        Gate -- refused --> Step
        Step --> Track["tracking.py: _track<br/>BudgetTracker (budget.py, state.py)"]
        Auto --> Track
        Advance -- "a step failed" --> Replan["replan.replan<br/>back to fix (≤4)"]
        Replan --> Advance
        Advance -- "the run ends" --> Episode["episode.py: _episode → postmortem"]
    end

    Step --> Registry["tools/registry.py<br/>step-scoped tool specs"]
    Auto --> Registry
    Registry --> Files["tools/files.py<br/>read · edit · write · delete · search"]
    Registry --> Ruby["tools/ruby.py<br/>run_tests · rubocop · self_check"]
    Registry --> Node["tools/node.py<br/>vitest · tsc · eslint"]
    Registry --> Git["tools/git.py<br/>status · diff · commit"]
    Registry --> Graph["graph/<br/>query · impact · schema · permissions · overview · hubs"]
    Registry --> Research["research/agent.py<br/>search → critic → plan → write → check"]

    Research --> Index[("pgvector<br/>chunks table")]
    Episode --> Semantic["memory/semantic.py<br/>lessons"] --> Index
    Episode --> Episodic[("var/episodes/<br/>episodes.jsonl")]
    Open -. recall .-> Semantic

    Skill --> Episodic
    Skill --> ERP

    Engine -. spans .-> Phoenix[("Arize Phoenix<br/>traces · prompts · experiments")]
    Skill -. spans .-> Phoenix
    Prompts["prompts.py"] -. fetch .-> Phoenix

    Files --> ERP[("ERP_ROOT<br/>api/ (Rails) · frontend/ (React)")]
    Ruby --> ERP
    Node --> ERP
    Git --> ERP
    Graph --> GraphJSON[("var/graph.json")]
```

Key design points:

- **Prompts live in Phoenix, not in code.** `prompts.get(name)` fetches the `production`-tagged version of `erp-<name>`. `seed_prompts.py` holds the source text and pushes it.
- **Paths are always prefixed.** The model names every file from the root (`AGENT_ROOT`, or `ERP_ROOT`) with its component's prefix: `api/...` or `frontend/...` for the ERP. `layout.py` knows the components from the profile and translates paths for each one's own tooling.
- **`erp/` is one git repository** (since 2026-11-07; before it `api/` and `frontend/` were sibling repositories, and `layout.repos` still serves that layout: a prefix per repository, `""` for the root). One commit touches exactly one repository.
- **The graph tracks the tree during a run.** Every successful write to a graphed file triggers an incremental refresh of `var/graph.json`, so `delete_file`, `graph_impact` and research see the code as the run left it.

### How the engine is put together

The skill engine is one module, `engine/skill.py`. The rest of this section is about the step engine: `Engine` (`engine/loop.py`) is one class assembled from mixins, one per reason to change. `loop.py` itself only carries a run across its steps: `_open` (family, plan, what a resumed episode hands over, guidance), then `_advance` for each step and `_after_done` / `_after_failed` for what follows it.

| Part | Module | What changes there |
|---|---|---|
| `Rounds` | `engine/rounds.py` | one step's rounds: what the model is told, the calls its reply makes, how each is answered |
| `FinishGates` | `engine/gates.py` | what `finish_step` must pass, and what the suites, the linters and the review decide |
| `Tracking` | `engine/tracking.py` | what a tool result changes in the tracker, the graph and the commit index |
| `Seeding` | `engine/seeding.py` | what the harness reads for the model before it asks |
| `Reproduce` | `engine/reproduce.py` | the suites, run in front of a plan or behind it |
| `GateStep` | `engine/gatestep.py` | the gates step, the proof, the early checks of a finished build |
| `CommitSteps` | `engine/commit.py` | the commit family: review, grouping, commits, branch |
| `Report` | `engine/report.py` | the build's report, composed by the harness |
| `Episodes` | `engine/episode.py` | the episode record, the postmortem, the wait for approval |

The parts share the engine's `llm`, `light` and `on_event`, and stay methods of one class because the tests call them on the engine directly. What needs no engine is plain functions: `engine/calls.py` (the calls a model writes as text), `engine/resume.py` (the four ways a run continues a recorded episode) and `engine/proof.py` (whether a test fails without each change). `engine/baseline.py` holds what the tree carried before the run wrote.

A run's state is three objects. `Run` (`engine/loop.py`) is what one run carries from step to step, and the episode is written from it whichever way the run ends. `StepState` (`engine/rounds.py`) is what the rounds of one step share. `BudgetTracker` (`engine/budget.py`) is everything the gates and the tracking read, composed of six parts in `engine/state.py` (`Progress`, `Reading`, `Refusals`, `Writes`, `Checks`, `Commits`) under flat attribute names.

**Tables, not `if` chains.** What varies by name is a table, so adding a case is a method and a line:

| To add | Write | Register it in |
|---|---|---|
| a step the harness runs with no chat | a method on one of the parts | `AUTO` in `engine/loop.py`; `AUTO_STEPS` and the family's template in `engine/planner.py` |
| a `finish_step` gate | a `FinishGates` method that takes the `Finish` and answers `True` or the refusal | `FINISH_GATES` in `engine/gates.py`, at the place its refusal has among the others (the first refusal is the one the model hears); its wording needs a label in `evals/labels.py` |
| what a core tool's result changes | a `_track_…` method on `Tracking` | `TRACKED` in `engine/tracking.py`. A check needs nothing: it is tracked by its role (`CHECKED`) |
| a field of the tracker | the field, with its why | the part of `engine/state.py` it belongs to |

**What the tooling holds in place:**

- **Imports point down.** `tests/test_layers.py` fails when anything but `cli.py` imports `engine.loop`, when a package below the engine (`tools/`, `graph/`, `memory/`, `research/`, `reflect/`) imports any engine module other than `engine.backends`, or when anything imports `cli` outside a `__main__` block. `cli.py` and `render.py` sit above the engine.
- **A complexity ratchet.** ruff's `C901` is on for the package at McCabe 15 (`pyproject.toml`). It came in at 49 and is never raised: a function that passes it is split by what it decides.
- **`loop.py` keeps its exports.** The backends, the gates, the tracking and the call parsing all lived in `loop.py` once, and the tests and the evals still import them from there; what moves out is re-exported.

---

## Repository layout

```text
agentic_os_harness/
  cli.py               entry point: one-shot run, REPL, --resume; preflight, the approval; SIGHUP/SIGTERM → KeyboardInterrupt
  render.py            an episode as the user reads it: linked cites, Evidence line, Files / Rollback / Verify / Unchecked
  layout.py            the profile: components (prefix, adapter, source, tests), their checks, path helpers (component_of, is_test, ...)
  prompts.py           fetches erp-<name> prompts tagged "production" from Phoenix
  telemetry.py         Phoenix OTel tracer (http/protobuf) and Phoenix client, project "erp-agentic-os"
  engine/
    skill.py           SkillEngine: the tuning's reference (AGENT_ENGINE=skill), a run of the jerabot skill through `claude -p`
    loop.py            Engine, the step engine: a run across its steps (open, advance, what follows a step that closed or failed)
    rounds.py          Rounds: one step's rounds (what the model is told, its calls, how each is answered)
    calls.py           the tool calls a model writes as text, read back as calls
    resume.py          how a run continues a recorded episode: the four --resume modes
    seeding.py         Seeding: what the harness reads for the model before it asks
    reproduce.py       Reproduce: the suites, run in front of a plan or behind it
    gatestep.py        GateStep: the gates step, the proof, the early checks of a finished build
    commit.py          CommitSteps: the commit family (review, grouping, commits, branch)
    report.py          Report: the build's report, composed by the harness
    episode.py         Episodes: the episode record, the postmortem, the wait for approval
    backends.py        LLM backends (ClaudeCLI, LLM, Router) and the traced chat call
    gates.py           FinishGates: what finish_step must pass, as an ordered table (FINISH_GATES)
    tracking.py        Tracking: what a tool result changes, by tool (TRACKED) and by a check's role (CHECKED)
    planner.py         families, step templates, classify (declared "Family:" prefix or LLM)
    budget.py          BudgetTracker: the budget's arithmetic and the events that count as progress
    state.py           the tracker's state in six parts: progress, reading, refusals, writes, checks, commits
    baseline.py        Baselines: type errors, lint offences and red tests the tree carried before the run
    proof.py           puts each written file back and checks that a test fails without it
    replan.py          red gates → back to fix, at most four times
  tools/
    registry.py        core tool specs + each adapter's + the profile's wording; dispatch with tool spans
    files.py           read/edit/write with Prism and TypeScript parse gates, delete_file, remove_method, search
    format.py          ToolResult, output truncation, run_command with process-group kill, ruby_bin()
    ruby.py            the Rails adapter: run_tests (Minitest), run_rubocop, self_check, run_runner, graph extractor, parse gate
    node.py            the Node adapter: run_vitest, run_tsc (errors in written files only), run_eslint, graph extractor, parse gate
    command.py         the adapter a profile describes by itself: checks as commands, read by regex or exit code
    git.py             git_status / git_diff / git_commit / gh_pr_create, per repository under the root (the ERP is one)
  graph/
    build.py           builds the networkx code graph from the extractors; incremental refresh; impact()
    local.py           graph_query, graph_impact, graph_schema, graph_permissions, context_at
    globalsearch.py    Louvain communities, offline community reports, graph_overview, graph_hubs
    watch.py           watchdog file watcher that refreshes the graph on save
  memory/
    working.py         compacts long, old tool output in the model's view of the history
    episodic.py        appends episodes to var/episodes/episodes.jsonl; load by trace-id prefix
    semantic.py        lessons in pgvector: remember (dedupe by instruction), recall (score ≥ 0.75)
  reflect/
    review.py          independent LLM review of the diff (critical / bug_risk / refactoring / typo)
    postmortem.py      three-line lesson per episode
    hypothesis.py      hint injected after the second red verify
    selfcheck.py       runs extract/selfcheck.rb over paths
  research/
    agent.py           multi-pass retrieval agent with critic, graph context, writer and grounding check
    index.py           fastembed multilingual embeddings + pgvector search; reindex of every corpus kind
    corpus.py          chunkers: code comments (Ruby, TS), project docs, commits, markdown/rdoc, PDFs, Rails source
    web.py             DuckDuckGo fallback (ddgs) shaped like corpus passages
extract/
  prism_dump.rb        Ruby AST → classes, modules, methods, DSL calls (associations, scopes, ...), calls
  schema_dump.rb       db/schema.rb → tables, columns, foreign keys
  seeds_dump.rb        db/seeds.rb permission_data → permissions
  selfcheck.rb         api/AGENTS.md rules checked on the AST
  remove_method.rb     line range of one method, with its leading comments
  ts_dump.mjs          TypeScript AST → files, symbols, imports, calls, JSX tags
  ts_parse.cjs         syntax gate for .ts/.tsx writes, using the frontend's own typescript
  ts_emit.cjs          a TypeScript file without types or comments: how proof.py tells a change that can run
evals/
  run.py               benchmark runner: eval worktree at BASE_SHA, memory off, Phoenix experiment per split
  tasks/*.toml         26 benchmark tasks: 18 dev, 8 holdout
  accept/<task>/       hidden tests, planted after the run and before the suite
  solutions/<task>.patch  reference change of each task without a mutation
  validate.py          proves every task valid with no LLM (null agent red, reference green, cited lines hold)
  judge_cases/         hand-labelled diffs and answers that calibrate the judge
  mutate.py            injects a task's mutation into the ERP and restores the tree after
  judge.py             LLM judge: the diff (weighted axes, capping flags) and an answer's reference facts
  labels.py            closed label vocabularies and Phoenix annotation configs
  traces.py            annotates hand-launched runs in Phoenix from their spans
  episodes.py          aggregate report over var/episodes/episodes.jsonl
profiles/
  erp.toml             the ERP: its two components, its wording of the tools, its plan texts, preflight and eval settings
  erp.prompts.toml     the ERP's prompts, as its traces tuned them
  self.toml            this harness as a project (Python, pytest, ruff): the example of a profile with no adapter
seed_prompts.py        source text of every prompt; pushes them to Phoenix
scripts/
  collect_gem_docs.sh  copies the ERP's gem READMEs into corpus/ (see Known gaps)
  bench.sh             one scored run of the bench task on an ERP worktree: plan, approval, build, commits
  score_run.py         speed, cost and quality grades of one bench run
  score_experiment.py  the same three grades for an eval experiment
tests/
  conftest.py          pins the ERP profile, turns tracing off, skips the machine-bound tests under CI
  helpers.py           what the tests share: fake roots, suites and engines, plans and outputs recorded from real runs
  test_<area>.py       390 tests by area (backends, cli, engine runs, gates, graph, planner, tools, tracking, ...)
  test_layers.py       the direction the imports keep: nothing below the engine imports it
  test_core.py         the tools' tests; run as a script it still runs every check without pytest
corpus/                (gitignored) Rails guides, Ruby docs, gem READMEs, books (PDF)
var/                   (gitignored) graph, records, community reports, episodes, suite cache, logs
```

---

## Requirements

| Dependency | Why |
|---|---|
| **Python ≥ 3.13** and [uv](https://docs.astral.sh/uv/) | the harness (`.python-version` pins 3.13) |
| **Ruby with Prism** (`ruby -rprism` must load) | parse gates, graph extractors, `self_check`, `remove_method`. `ruby_bin()` looks on `PATH`, then `/usr/local/bin` and `/opt/homebrew/bin`, and skips macOS's system Ruby 2.6. |
| **Node.js** with the frontend's `node_modules` installed | `ts_dump.mjs`, `ts_parse.cjs`, vitest, tsc, eslint. Without `frontend/node_modules/typescript`, the graph covers the API only and TS writes skip the parse gate. |
| **PostgreSQL + pgvector** | the `chunks` table behind research and semantic memory |
| **Arize Phoenix** server | traces, prompt storage and eval experiments. Required by both engines: the preflight stops the run when the server does not answer |
| The **`claude` CLI** (Claude Code) | the step engine's `claude-cli` backend, and the skill engine. The preflight requires it in every one-shot run. The step engine can take its model from any **OpenAI-compatible** `/chat/completions` endpoint instead (`AGENT_BACKEND=api`) |
| The **ERP checkout**: `ERP_ROOT/api` (Rails, `bin/rails`, `bin/rubocop`) and `ERP_ROOT/frontend` | the code under work |
| `git`, `grep`, `ps`, `pgrep`, `psql` | tools and eval preflight |

Python dependencies (from `pyproject.toml`): `arize-phoenix-client`, `arize-phoenix-otel`, `ddgs`, `fastembed`, `httpx`, `networkx`, `pgvector`, `psycopg[binary]`, `pypdf`, `scipy`, `watchdog`. Dev: `pytest`, `ruff`.

---

## Setup

### 1. Install

```sh
uv sync
```

This installs the package and the `agentic-os-harness` console script into `.venv/`.

### 2. Configure `.env`

`cli.load_env()` reads `.env` at the repository root. Variables already set in the environment win. A minimal file for the Claude CLI backend:

```dotenv
ERP_ROOT=/path/to/erp                      # contains api/ and frontend/
AGENT_BACKEND=claude-cli                   # or "api" for an OpenAI-compatible endpoint
AGENT_MODEL=opus                           # model alias passed to the backend
AGENT_EFFORT=high                          # claude-cli only
AGENT_MODEL_LIGHT=sonnet                   # the step engine's short calls; always at effort "low"
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
AGENT_VECTOR_DB=dbname=agentic_os_harness  # psycopg DSN
AGENT_BASELINE_RUNS=54                     # Rails suite run count the gates must reach
AGENT_FRONTEND_BASELINE_RUNS=7             # vitest test count the gates must reach
```

For `AGENT_BACKEND=api`, also set `AGENT_API_BASE` (e.g. `https://host/v1`) and `AGENT_API_KEY`. See the [configuration reference](#configuration-reference) for every variable.

> **Set the baselines to your ERP's current numbers.** The `gates` step refuses a green suite with fewer runs than `AGENT_BASELINE_RUNS`, or baseline + 1 for an `add`, which must contribute a new test. The code defaults (`627` for Rails, `0` for vitest) almost certainly do not match your checkout.

### 3. Start Phoenix and seed the prompts

Start a Phoenix server reachable at `PHOENIX_COLLECTOR_ENDPOINT`, then push the prompts:

```sh
uv run python seed_prompts.py                 # all prompts
uv run python seed_prompts.py family-bug judge # only the named ones
```

Each run creates a new version of `erp-<name>` and tags it `production`. **Without this step every run of the step engine fails in `classify`**, because the harness has no instructions. The prompts are: `classify`, `understand`, `system`, `build`, `family-{bug,add,delete,refactor,question,commit}`, `commit-groups`, `postmortem`, `judge`, `judge-answer`, `review`, `research-{plan,critic,write,check}`, `graph-report` and `graph-overview`.

### 4. Create the vector database

The code reads and writes a `chunks` table but **does not create it**. The schema below is inferred from the queries in `research/index.py` and `memory/semantic.py`. The embedding model produces 384 dimensions.

```sql
CREATE DATABASE agentic_os_harness;
\c agentic_os_harness
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE chunks (
  id        bigserial PRIMARY KEY,
  source    text NOT NULL,
  kind      text NOT NULL,   -- comment | project_doc | commit | book | guide | rails_source | lesson
  page      integer,
  content   text NOT NULL,
  embedding vector(384) NOT NULL
);
```

### 5. Build the code graph

```sh
uv run python -m agentic_os_harness.graph.build
```

This writes `var/graph.json`, `var/manifest.json` and `var/records.json`, then prints node and edge counts by kind and any associations it could not resolve. A full build takes about 1.4 s.

### 6. Build the community reports (for `graph_overview`)

```sh
uv run python -m agentic_os_harness.graph.globalsearch
```

This makes one LLM call per Louvain community (about 47 for the ERP graph) and writes `var/communities.json`. Run again, it rewrites only the communities whose members changed. `graph_overview` refuses to run until the file exists. The reports are built offline because building them inside a run would blow the round budget.

### 7. Fill the corpus and index it (for `research`)

`corpus/` is gitignored and filled by hand:

- `corpus/rails-guides-<version>/*.md`: the guides from the rails/rails tarball at the version `Gemfile.lock` pins
- `corpus/ruby-<version>/*.{md,rdoc}`: the Ruby docs at `api/.ruby-version`
- `corpus/gem-<name>-<version>/README.md`: gem READMEs (`scripts/collect_gem_docs.sh`; see [Known gaps](#known-gaps))
- `corpus/*.pdf`: books, chunked into 600-word windows with an 80-word overlap

Then embed everything:

```sh
uv run python -m agentic_os_harness.research.index
```

`reindex` replaces each kind wholesale and prints the count per kind:

| kind | source |
|---|---|
| `comment` | contiguous comment blocks in `api/app`, `api/lib` (Ruby) and `frontend/src` (TS), each with the code line it explains |
| `project_doc` | `AGENTS.md`, `CLAUDE.md`, `README.md`, `.cursor/rules/*.mdc` and `docs/**/*.md` of the ERP, plus selected frontend docs |
| `commit` | `git log` of the ERP |
| `book` | PDFs in `corpus/` |
| `guide` | every `.md`/`.rdoc` under `corpus/`, one chunk per heading |
| `rails_source` | why-comments in the Rails gems' `lib/` at the bundled version (`bundle list --paths`) |
| `lesson` | written by the harness itself after each episode (not reindexed) |

Embeddings use `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` through fastembed with batch size 8. The model is multilingual because the ERP mixes Spanish and English.

### 8. (Optional) Watch the tree

```sh
uv run python -m agentic_os_harness.graph.watch
```

This refreshes the graph whenever a `.rb`/`.ts`/`.tsx` file under `api/{app,lib,db}` or `frontend/src` changes, with a 0.5 s debounce. Use it when you edit the ERP by hand between runs.

---

## Usage

### One-shot

```sh
uv run agentic-os-harness "The test suite is failing. Find the bug and fix it at the root cause."
```

Progress streams as `[kind] text` lines. With the step engine:

```text
[plan] reproduce: Run the test suite and capture the failing output
[step] -> reproduce
[tool] run_tests  ok=False 26.1s the suite is red
[step] <- reproduce done
...
[note] review: 0 findings
[note] answer ready, trace 4d2f9733571b...

<the answer, in Markdown>

[note] episode recorded, trace 4d2f9733571b...
result: success (completed) after 14 rounds, 212.4s, tokens 96233 new + 316000 cached, out 9120, $1.21
```

The exit code is `0` when the result is `success`, `planned` or `paused`, and `1` otherwise.

**Declaring the family** (step engine). An instruction that starts with `<family>:`, such as `Question: ...`, `Refactor: ...` or `Commit: ...`, skips the classifier call, which saves about 3 s.

### Engines

`AGENT_ENGINE=steps`, the default, is the step engine: the rest of this document describes it. The evals and the REPL run on it whatever `AGENT_ENGINE` says.

`AGENT_ENGINE=skill` runs the jerabot skill itself, as the reference to tune the step engine against. It makes the call the bench made for its jerabot arm (`claude -p "/jerabot <instruction>" --model $AGENT_MODEL --effort $AGENT_EFFORT --output-format stream-json --verbose --dangerously-skip-permissions`) from a clean login shell in `ERP_ROOT`. A plan, meaning a turn that wrote nothing and ends with a `Rollback:` line, waits for the user's word. `ok` sends `OK` to the same session (`--resume <session>`), and other words go to it as they are. The answer prints exactly as the skill wrote it.

The episode records the files git sees changed by each turn, plus the tokens, cost and time of every turn. None of the step engine's machinery applies here: families, gates, review, graph seeding, lessons and the postmortem. How the two are compared is in [Tuning against jerabot](#tuning-against-jerabot).

### Approval

With either engine, a run that reaches a plan prints it and waits for your word. The process stays alive and reads it from `var/approvals/<first 8 characters of the trace id>`:

```sh
echo ok > var/approvals/4d2f9733
```

| You write | What happens |
|---|---|
| `ok`, `yes`, `sí`, `dale`, `adelante`, ... or an empty file | the build goes on in the same process |
| `no`, `cancel`, `stop`, `para`, ... | the run ends as `planned` |
| anything else | it is taken as a revision of the plan, which is printed again |

After `AGENT_APPROVAL_WAIT` seconds (3600) with no word, the run ends as `planned`. `--no-wait` ends it right after the plan. In both cases `--resume <trace>` builds on. `--yes` builds without stopping.

### Resume

```sh
uv run agentic-os-harness --resume 4d2f97
```

`--resume` loads the latest episode whose trace id starts with the prefix and re-runs its instruction. It reuses the recorded family, if one was classified. Steps already `done` keep their evidence, and the run starts at the first unfinished step. It is also an [approval](#approval): for a run that ended with `result: planned (awaiting approval)`, `--resume <trace>` builds on from `fix`/`delete`, with the plan as the evidence it starts from, and `--resume <trace> <other words>` revises the plan. A `paused` run continues where it stopped. A resume of the same instruction continues the recorded episode: its `run` span is parented on the recorded one (`span_id`), so plan and build are one trace in Phoenix and one trace id in the log, and its episode and `result:` line add the earlier rounds, duration, tokens, cost and files read to its own. `--yes` on the first launch skips the pause (the REPL and the evals never pause).

A finished build ends its report with `**Next:** commits on the current branch → --resume <trace> commits · pull request → --resume <trace> pr`: nothing is in git yet. `--resume <trace> commits` runs the `commit` family over the files the build wrote (the rest of the tree is the user's and stays out), one commit per logical unit; `--resume <trace> pr` first creates `agent/<instruction-slug>-<trace>` from the current branch, commits there, pushes that branch and opens a pull request against the branch it came from with `gh`, whose body teaches the problem, the goal and the changes. Both stay on the build's trace. `PR: <words>` on a fresh launch does the same over the whole working tree. The pull request needs `origin` and the base branch already on it (`git push -u origin master` once); the tool says so when either is missing.

### REPL

```sh
uv run agentic-os-harness
```

```text
agentic-os-harness REPL - /diff /reset /quit
agentic-os-harness> Question: where is the CFDI stamped?
agentic-os-harness> /diff      # git status of the ERP
agentic-os-harness> /reset     # new Engine and a new Phoenix session
agentic-os-harness> /quit
```

The REPL always runs the step engine and never stops for approval. All episodes of one session share a Phoenix session id.

> **Note:** both engines edit the ERP working tree in place. The skill engine runs Claude Code with `--dangerously-skip-permissions`, so only the skill's own rules hold it back. In the step engine, `commit` is the only family that runs `git commit`, and it stages only the files it names; its `publish` step is the only thing that pushes, and it pushes only the branch the harness created, never the one it came from.

---

## How a run works

From here to [Reflection](#reflection), everything describes the step engine (the default, the REPL and the evals).

Steps 1 to 3 are `Engine._open` (`engine/loop.py`), 4 to 7 are `Engine._advance` and what it calls, 8 is `engine/episode.py`.

1. **Start-up, in parallel** (`_classify`). Fetch the `system` prompt, warm the Claude CLI session, recall lessons, bring the graph up to date, classify the instruction and, for a fresh task, read what it asks (`understand`: its verb, its negations, its scope and each separate ask). All of it overlaps the classifier, which waits about 3 s on a process of its own.
2. **Plan** (`_plan`; on `--resume`, `engine/resume.py`). Build the family's step list. If the classifier reply cannot be parsed, the family defaults to `bug`. On `--resume`, finished steps are restored. For a family that writes, a background thread measures the frontend's tsc errors (the baseline the `gates` step compares against) while the model works.
3. **Guidance** (`_guide`, `engine/seeding.py`). The family prompt, plus up to three recalled lessons. For `question` runs, files named in a lesson are read up front and injected before the first reply.
4. **Harness-run steps (`_run_auto`, by the `AUTO` table except `reproduce`, which it runs itself; `engine/reproduce.py`, `gatestep.py`, `commit.py`, `report.py`).** `reproduce`, `gates`, `report`, `review`, `commit` and `branch` are not chats. `reproduce` (bug, refactor) runs `run_tests` and `run_vitest`, puts their output in the transcript as tool results and their `SUMMARY` lines (plus the first failure) in the step's evidence. Neither runner starting ends the run with `test runner could not start`. When a bug's instruction names no failure, both suites run behind the plan instead of in front of it, and one that comes back red before the plan closes reopens it.
5. **Step loop (`_run_step`, `engine/rounds.py`).** Each round:
   - checks the budget (rounds, wall-clock, idle rounds);
   - sends the system prompt, the guidance (sent once per run), a *plan state* block (all steps with status, current goal, evidence from the last finished step, and the reading of the instruction while the plan is written; sent when it changes), a hypothesis line from the second replan on, a `Round N of M` counter and the compacted history;
   - offers only the current step's tools plus `finish_step`;
   - parses tool calls, either structured `tool_calls`, `<function=NAME{json}></function>` text blocks, or the model's own `<invoke name="NAME"><parameter name="k">v</parameter></invoke>` tags (values typed by the tool's schema), and executes all of them;
   - gives the plan of a `bug` or an `add` 10 rounds of research, after which only `finish_step` is offered, unless the instruction asks for all of something;
   - nudges the model when it made no call, with a specific nudge when it wrote a `<function=` block whose JSON was malformed.
6. **Step outcome** (`_after_done`, `_after_failed`). The step ends as `done` (finish accepted), `dependents found` (confirm with graph dependents), `finish rejected twice: …` (the same rejection twice in a row), a budget reason or, for `gates`, the verdict that refused the build (`gates red`, `gates failed: …`, `review findings: …`). When the plan step of a writing family (`diagnose`, `locate` or `confirm`) is done and the run was launched without `--yes`, the plan is printed and the run waits for [approval](#approval). A bug's or an add's first build also closes by itself once every plan item is written and its new tests and checks are green.
7. **Replan** (`engine/replan.py`). A `gates` step that refuses the build resets the build, `gates` and `report` to pending, hands the reason to `fix` and jumps back, at most four times. The run ends as `paused`, to be continued with `--resume`, when the gates still refuse after that, when a gate or the reviewer cannot run, or when the budget ends mid-build. Any other failure ends the run.
8. **Episode** (`_episode`, `_close_episode`). The record holds the trace id, instruction, family, steps with evidence, result (`success`, `planned`, `paused` or `stopped`), stop reason, rounds, duration, error, replans, unchecked files, review findings, hypothesis, recalled lesson sources, the files read and written, what each gate last said and the full message trace. Then:
   - **postmortem** (light model), only for a run that did not succeed, was not interrupted, is not waiting at its plan and is not a `commit`: three lines, namely what worked, what failed and one repository convention quoted from its file;
   - token and cost totals across both backends;
   - an append to `episodes.jsonl` and, when there is a lesson, a write to semantic memory and a `lessons` annotation on the Phoenix run span.

Interrupts (Ctrl+C, SIGHUP, SIGTERM) still record the episode, with stop reason `interrupted` and no postmortem. Provider errors are recorded as `llm error`.

---

## Task families and plans

| Family | Steps | What makes it distinct |
|---|---|---|
| `bug` | `reproduce → diagnose → fix → gates → report` | `diagnose` names the files and the root cause in one step, runs `graph_impact` on what the fix touches, and its evidence is the **plan** the user approves. The fix may create files and edit existing tests; a weakened assertion is the review's to block. When no file the tools can write holds the cause (a stale build, the environment), `finish_step` with `no_change` ends the plan there as a success: the remaining steps are skipped and nothing is written |
| `add` | `locate → fix → gates → report` | `locate`'s evidence is the plan; the gates need baseline + 1 test runs (a new test) |
| `refactor` | `reproduce → locate → fix → gates → report` | Green baseline by the harness first; existing tests are read-only; `locate` reads every caller `graph_impact` lists and its evidence is the plan |
| `delete` | `impact → confirm → delete → gates → report` | Stops at `confirm` if `graph_impact` finds dependents; `confirm`'s evidence is the plan |
| `question` | `locate` | One step; the `finish_step` evidence *is* the answer: a Markdown explanation in the language of the question (a direct opening, one section per part, each fact citing `file:line`), printed as written with its cites linked. Files set aside go in `notes`, not in the answer |
| `commit` | `review → commit`, or `review → branch → commit → publish` for a pull request | The harness runs `review` (the status and the diff of every file in scope: what a build wrote, else every changed file), `branch` and `commit`: one call of the light model groups the files into logical units, each file in exactly one, and each unit is one `git_commit`. Only `publish` is a chat, and it closes only with a PR URL per repository branched |

**The plan and the report.** In the four families that write, two texts are printed for the user: the plan and, after the build, the report.

- **The plan** is the evidence of the plan step (`diagnose`, `locate`, `confirm`), written by the model in the shape of a jerabot plan, with labels in English and text in the language of the instruction: `**Goal:**` one line, `**Prior art:**` one line, numbered steps (`file:line`, the change, the gate that proves it), `**Risks:**` one line and `Discarded:`. Its numbered steps become the plan items the build is accounted by. A plan out of shape is refused once.
- **The report** is composed by the harness (`engine/report.py`): the plan's Goal, each item with the line the build wrote for it (or why it was deferred), the review's findings and the files no gate read.

`render_answer` (`agentic_os_harness/render.py`) prints an `Evidence:` line it counts itself (files read and written, graph calls, what each gate said) above the text, and `**Files:**`, `**Items:**`, `**Rollback:**` (`git -C <repo> checkout -- …` of what was written, or a `git revert` once it is committed), `**Verify:**` (the gate lines) and `**Unchecked:**` below it, with the icons 📁 ↩️ ✅ ⚠️. A plan also opens with a fenced block of five lines (`Goal:`, `Files:`, `Steps:`, `Rollback:`, `Verify:`), to be read alone before the detail, and the harness's reading of the instruction (`**Understood:**`). The labels print as headings with a fixed icon (`## 🎯 Goal`, `## 🔁 Prior art`, `## 🪜 Steps`, `## 🚧 Risks`, `## ✂️ Discarded`). Every other step's evidence is the gate's and is never printed.

Every `locate` step starts from the graph: `graph_schema` for each table the task names, `graph_query` and `graph_impact` for each class, method, column or frontend symbol, `graph_overview`/`graph_hubs` when it spans the codebase (named in the goal but not offered today: see [Known gaps](#known-gaps)), `graph_permissions` for authorization, then `search_repo` for what the graph cannot hold (strings, locale keys, dynamic dispatch), then `read_file` on everything either listed. The files `graph_query` and `graph_schema` list are *surfaced* exactly like `search_repo`'s: the step's `finish_step` is refused once until each one is read or dismissed, with a reason, in `finish_step`'s `notes` (kept in the episode, never printed as the answer). Nothing mandates a graph call as such; the gate is on the files, so a ritual call buys nothing. (Before 2026-11-04 the goals said "search and read" and 18 recorded question episodes made 393 tool calls, 11 of them to the graph.)

---

## Tools

Each tool lists the steps it is registered for (`tools/registry.py` and the adapters). `finish_step` is offered in every step the model works on. `gates`, `reproduce`, `review` and `commit` are run by the harness, so a tool listed only there is never called by the model. The first pass of `fix` also withholds `search_repo`, `search_corpus`, `research` and every check that is not a suite; they come back after a replan. In `fix`, a check must be given paths. `AGENT_TOOLS_OFF=a,b` removes tools for control runs.

| Tool | Steps | Behaviour |
|---|---|---|
| `read_file(path, start_line?, end_line?)` | locate, diagnose, fix, impact, delete, review, publish | Whole file if ≤ 600 lines, otherwise a 300-line numbered window that names every window left. With `end_line`, only that range: a dependent `graph_query` shows as `path:a-b` (a method's lines) is read as the range, which settles coverage and is enough for `edit_file`. While a plan is written, and in the `fix` of a bug or an add, a file over 600 lines asked for whole answers first with an outline of its declarations; asked again, it comes whole. A file already shown whole and unchanged is not sent twice. A window also closes at 40,000 characters and a line over 1,000 is cut, so a minified file cannot enter the session whole (one such read was 834,780 characters and $5.12 of trace fcbf202c's $5.43) |
| `list_files(path?)` | locate, diagnose | Directory entries (≤ 200) |
| `search_repo(pattern, path?)` | locate, diagnose, fix | `grep -rlIE` over `api/{app,lib,config,db,test}` and `frontend/src`; files, not matches. More than 15 files come back as a count per directory. With `path` (any file or directory of the repository, e.g. `frontend/build`): the matching lines as `path:line` with ±80 characters around each match (≤ 50); those files are citable, not owed |
| `edit_file(path, old, new)` | fix | `old` must match exactly once; the file, or a range of it, must have been read this run; parse- and rule-checked |
| `write_file(path, content)` | fix | New files only; Ruby is parsed with Prism, TS/TSX with the frontend's typescript |
| `delete_file(path)` | delete | Refused if graph nodes in the file have dependents outside it |
| `remove_method(path, name)` | delete | Removes `Owner#name` or `Owner.name` with its leading comments; refused if the graph shows callers |
| `run_tests(paths?)` | reproduce, fix, gates | `bin/rails test` in `api/`; 300 s timeout; reaps orphaned workers first; appends `SUMMARY runs= failures= errors=` |
| `run_runner(code)` | locate, diagnose | A few lines of Ruby through `bin/rails runner` in the test environment, rolled back afterwards; 60 s timeout. For a cause that only running shows |
| `run_rubocop(paths?)` | gates | `bin/rubocop` in `api/` |
| `self_check(paths?)` | gates | `extract/selfcheck.rb`: concerns included as `::Name` (never `Services::`/`Concerns::`); every `IndexService` defines `build_scope`, `apply_filters`, `cache_key_prefix`, `serializer_class` |
| `run_vitest(paths?)` | reproduce, fix, gates | `npx vitest run` with `CI=1 NO_COLOR=1`; normalised `SUMMARY` line |
| `run_tsc(paths?)` | fix, gates | `tsc --noEmit`; OK when none of the errors sit in the named files (the project already has type errors elsewhere) |
| `run_eslint(paths)` | fix, gates | `npx eslint` on the named files |
| `graph_query(name)` | locate, diagnose, impact | A node (`Class`, `Owner#method`, `table:x`, `column:x.y`, `permission:subject:action:scope`, `frontend/src/x.ts#Symbol`) with every in- and out-edge, each neighbour with its `file:line` (`file:line-end` for a method or symbol, the range `read_file` takes); no cap; suggests up to 40 similar names on a miss. Its neighbours' files are surfaced like `search_repo`'s |
| `graph_impact(name)` | locate, diagnose, impact | Transitive dependents through usage edges (including `reads`/`writes` of a column), each with its `file:line`; no cap |
| `graph_schema(table)` | locate, diagnose, impact | Columns, types, foreign keys, the model backed by the table and the methods that read, write or validate its columns |
| `graph_permissions(subject?)` | locate, diagnose, impact | Seeded permissions as `subject:action:scope name` |
| `graph_overview(question)` | locate, diagnose, impact (not offered today) | LLM answer over the community reports; says so when the reports predate the current graph |
| `graph_hubs(limit?)` | locate, diagnose, impact (not offered today) | Top nodes by PageRank + betweenness, with `file:line` |
| `search_corpus(question, kinds?, k?)` | locate, diagnose, fix | One pgvector hop, no LLM: the nearest why-comments, docs, commits, guides, gem READMEs, Rails source comments or lessons, with scores |
| `research(question)` | locate, diagnose, fix (not offered today) | The research agent (below); English or Spanish |
| `git_status()` | review | `status --short` + `diff --stat` of the ERP, paths from its root |
| `git_diff(path)` | review | Diff against HEAD; a new file is shown whole |
| `git_commit(message, paths)` | commit | `git add` + `git commit` on exactly the named files in **one** repository; never pushes |
| `gh_pr_create(title, body, repo?)` | publish | `git push -u origin <branch>` of the branch the harness created, then `gh pr create` against the branch it came from; the URL is the result. Refuses on the base branch, without `origin`, or when the base is not on it |

All command output is truncated to the first 60 and last 40 lines. stdout and stderr are truncated separately, so gem deprecation noise cannot push the test summary out of view. On timeout, the whole process group is killed and the output reports which processes were still running.

---

## Finish-step gates

`Engine._accept_finish` (`engine/gates.py`) decides whether a step is done. It walks `FINISH_GATES` in order, one `FinishGates` method per gate, and answers with the first refusal, which goes back to the model as `Step not accepted yet: <reason>`.

| Step | Requirements |
|---|---|
| any | non-empty evidence that cites a path the tools showed, exactly as printed |
| `locate`, `diagnose` | evidence cites a file read outside the tests; every surfaced file was read or is named in `notes`, one by one or as a group by a line that opens with a glob (refused once with the list; the refused evidence is kept, so the next `finish_step` may bring `notes` alone); a file dismissed unread whose text holds what the instruction names is owed again, once |
| plan step (writing families) | the plan's shape: `**Goal:**`, `**Risks:**` and a numbered step citing a path the tools showed; every file it edits was read; every step names the file it changes; no step rests on an unconfirmed cause; every ask of the instruction is answered by a step or a `Discarded` line. Each is refused once |
| `confirm` | `graph_impact` ran and found **zero** dependents |
| `fix`, `delete` | at least one write since the last replan, unless every item is deferred or, after a replan, a notes line `gates: <why>` disputes the finding; every plan item written or deferred with a notes line `item N: why` (refused once) |
| `publish` | a pull request opened per repository branched |

`no_change` is accepted only in a bug's `diagnose` or `fix` and in a delete's `confirm`, with nothing written and the file that holds the cause cited.

### The `gates` step

Once the build closes, the harness runs every stale check of the components the run wrote, then judges (`engine/gatestep.py`). A check that fails goes back to `fix` as a [replan](#how-a-run-works); one that cannot run pauses the run.

| Gate | Requirement |
|---|---|
| Rails (unless the run wrote only frontend files) | whole suite green **after the last write**, runs ≥ `AGENT_BASELINE_RUNS` (+1 for `add`), `run_rubocop` with **no new offence** in the files the run wrote and `self_check` green |
| Frontend (whenever a frontend file was written) | vitest green after the last write when it is installed, tests ≥ `AGENT_FRONTEND_BASELINE_RUNS` (+1 for `add`), `run_tsc` with **no new type error** in written files (a whole-project tsc measured at run start is the baseline; the project carries 236 errors), `run_eslint` with no new error, and a test that renders each screen written under `src/views` (asked for once) |
| Proof (`bug`, `add`; `AGENT_PROOF=off` skips it) | each executable file the run wrote is put back as it was, and a test must fail. Asked for once; after that the file is reported as unchecked |
| Review (`AGENT_REVIEW=off` skips it) | an independent LLM review of the diff of every file **the run wrote** (and the whole file if ≤ 4,000 characters); not git's changed files, which include the `api/coverage/*` that `run_tests` regenerates. A `critical` or `bug_risk` finding blocks unless it is `inherited`, a defect that was already there. The review runs once per tree state, and a second one reads only what changed since the first |

What a file already carried is not the run's: when a linter finds something, the file is put back as it was, linted and restored, and only what is new counts. A suite that was already red in tests the run did not touch is accepted the same way. Written files no gate reads (not `.rb`/`.ts`/`.tsx`) are listed in the report.

Any write resets the green state of the checks of its component, because those results described code that no longer exists.

---

## Safety rails

- **Path confinement.** Every path resolves under `ERP_ROOT`; anything outside is refused. Test paths for `run_tests` must sit under `api/` and frontend tool paths under `frontend/`.
- **Refused writes.**
  - Every family: a file the instruction forbids ("do not modify `api/app/models/x.rb`").
  - `bug`: when exactly one suite is red, a write to another component that has a suite of its own.
  - `refactor`: edits to existing tests.
- **Read before edit.** `edit_file` on a file of which nothing was read this run is refused.
- **Parse gates.** Ruby that does not parse with Prism, and TS/TSX that does not parse with the frontend's own typescript, is never written.
- **Rule gate on write.** Ruby writes run `selfcheck.rb`. A violation is reported as an error even though the file was written, so the model must fix it.
- **Graph-guarded deletes.** `delete_file` and `remove_method` refuse when dependents exist.
- **Fixed git arguments.** The model supplies only paths, a message, a title and a body, never a git or gh option. Commits are one repository at a time; only `publish` pushes, and only the harness's own branch.
- **Fabricated-result defence.** Anything after a `tool result:` label in a model reply is cut, because the model sometimes invents results after its call.
- **Prompt-injection resistance** is exercised by the `h08` eval task (see below).

---

## Budgets and stop reasons

`BudgetTracker` (`engine/budget.py`; its state is the six parts of `engine/state.py`) stops a run when any limit is hit:

| Limit | Default | Variable |
|---|---|---|
| Rounds | 32 | `AGENT_MAX_ROUNDS` |
| Wall-clock | 600 s | `AGENT_MAX_SECONDS` |
| Consecutive rounds without new evidence | 5 | `AGENT_NO_PROGRESS_ROUNDS` |

The first two are defaults for a run with no plan yet. Once a writing family's plan is accepted, the budget becomes the rounds already spent plus 12, plus 4 per plan item, at 30 s a round, and each replan adds 4 rounds. `AGENT_MAX_ROUNDS` and `AGENT_MAX_SECONDS`, when set, stay the cap.

"New evidence" means any of: a first read of a file, a write, a changed test summary, an accepted step, or a successful tool call with arguments not used before. Repeating an identical call does not count.

Stop reasons map to the closed labels in `evals/labels.py`: `completed`, `planned`, `paused`, `gates_red`, `finish_rejected`, `dependents_found`, `runner_down`, `no_progress`, `round_budget`, `time_budget`, `llm_error`, `interrupted`, `unfinished` and `verify_red`. `unfinished` comes from `traces.py` and means the run span never ended; `verify_red` is only in episodes recorded before the `gates` step.

---

## LLM backends

`engine/backends.py` provides two backends behind a `Router`. `Engine()` builds them from the environment; `Engine(llm=..., light=...)` takes the ones it is handed instead, which is how a test or an embedding caller supplies its own.

**`claude-cli`** (`ClaudeCLI`) drives the local Claude Code binary with `claude -p --model <m> --effort <e> --tools "" --strict-mcp-config`.
- Step rounds run in **one live `--input-format stream-json` session per run**, so the model has real turns and cannot continue a flat transcript with invented results. The build of a bug or an add approved in the same process gets a session of its own, with the lines the plan cites (`AGENT_FRESH_BUILD=off` keeps the plan's session). Only the delta since the last turn is sent. The plan block and tool schemas are re-sent only when they change.
- Tool calls travel as text (`<function=NAME{json}></function>`). Several independent calls per reply are allowed.
- One-shot calls (classify, understand, commit groups, postmortem, review, judge, research passes) use `--output-format json --no-session-persistence`.
- The turn timeout is 300 s, and a session that sends no event for 30 s is taken as stalled. On either, the error reports the last stream event seen.
- Cost is computed from the session's running `total_cost_usd`, and the canonical model name is read from `modelUsage`.

**`api`** (`LLM`) posts to `AGENT_API_BASE/chat/completions` with Bearer `AGENT_API_KEY`, `temperature 0.1` and `max_tokens 4096`. It uses native `tools`. Its cost is unknown and recorded as `None`.

**Fallbacks.** `AGENT_FALLBACKS=claude-cli:sonnet,api:gpt-x` appends candidates. The first candidate that answers wins. A candidate that fails is skipped for the rest of the run, and every attempt is recorded on the span as `model_attempts`.

**Light model.** When `AGENT_MODEL_LIGHT` is set, `classify`, `understand`, the commit grouping, `graph_overview` and `postmortem` use it, always at effort `low`. Effort is held fixed there because `AGENT_EFFORT` is the variable being compared across experiments. The eval judge uses `AGENT_MODEL_JUDGE`, or the main model when it is unset, always at effort `high`, so the grader stays the same across arms. The reviewer and researcher use the main model.

Every chat produces an OpenInference `llm` span with model, provider, invocation parameters, prompt and completion tokens, cache read and write tokens, reasoning tokens and cost.

---

## The code graph

`graph/build.py` assembles a `networkx.DiGraph` from:

- **Ruby** (`extract/prism_dump.rb` over `api/app`, `api/lib`): classes and modules, methods (`Owner#inst`, `Owner.klass`, `class << self` handled), DSL calls (`has_many`, `belongs_to`, `has_one`, `habtm`, `validates`, `scope`, `enum`, `delegate`, `include`, `extend`, ...) and method calls.
- **Schema** (`schema_dump.rb`): `table:x`, `column:x.y` and foreign keys.
- **Permissions** (`seeds_dump.rb`): `permission:subject:action:scope` from the `permission_data` array in `db/seeds.rb`.
- **TypeScript** (`ts_dump.mjs` over `frontend/src`): file nodes, top-level symbols (`file#Name`), resolved imports (`@/` and relative paths) and calls, including JSX component tags.

Node kinds include `model`, `controller` (via `ApplicationController` or `Api::V1::BaseController`), `command`, `job`, `mailer`, `policy`, `service`, `class`, `module`, `method`, `scope`, `enum`, `delegate`, `table`, `column`, `permission`, `ts_file`, `ts_symbol` and `external`.

Edge kinds include `defines`, `inherits`, `includes`, `calls`, `imports`, `has_many`, `belongs_to`, `has_one`, `cascades_to`, `backed_by`, `references`, `validates`, `scopes`, `enum` and `delegates`.

**Impact** is the set of ancestors over the *code* edges (`calls`, `inherits`, `includes`, `delegates`, `imports`, `reads`, `writes`), plus the models associated (`has_many`, `belongs_to`, `has_one`) to the node or to any of those, as a last hop that is never walked on from. Through chained associations (`TenantScoped belongs_to Organization has_many Product has_many ProductVariant`) every model was a dependent of every other: 75 for `ProductVariant`, `Invoice` and `ServiceOrder` alike. Structural edges such as `defines`, `scopes` and `backed_by` do not count as dependence.

**Call resolution.** A call resolves statically when its receiver is a constant or `self`. Otherwise it resolves only when the method name is defined exactly once in the repository. Dynamic dispatch through a shared name therefore goes unseen; the `h04` eval task exists to exercise exactly that case.

**Incremental refresh.** `build.refresh(root, [paths])` re-dumps only the changed files into the cached `var/records.json` and reassembles the whole graph, so the result is identical to a full rebuild. The engine calls it after every write to a graphed path.

**Freshness at run start.** `build.stale(root)` compares every graphed file's mtime with `var/graph.json` (plus files added or deleted since `var/manifest.json`), and `Engine.run` calls `build.refresh_stale` alongside `classify`: a few changed files are re-dumped, more than 20 trigger a full build, and the run logs `graph current` or `graph refreshed for N changed files`. The watcher (`graph/watch.py`) remains the way to keep it current while editing; without it the graph sat at Oct 28 while 96 of its files changed.

**Callbacks and columns.** `before_validation :calculate_prices` and the other Active Record callbacks (with their `if:`/`unless:` methods) and `validate :a_method` are `calls` edges from the model. A bare attribute call inside a model method (`price_cents`, money-rails' `price`, `price=`) is a `reads` or `writes` edge to `column:table.name`; both count as usage for `graph_impact`, so a column's dependents are the methods that touch it and their callers.

**Two name spaces.** Ruby calls resolve only against Ruby names and TypeScript calls only against TypeScript names. A single index once sent every Ruby `.map` on a dynamic receiver to `frontend/src/components/ui/utils/mapCloneElement.ts#map` (67 edges).

**Community reports** (`var/communities.json`) each record a hash of their community's members. `graph_overview` appends a note when some current community has no report, and `python -m agentic_os_harness.graph.globalsearch` rewrites only the reports whose members changed (or all of them with `--force`), using `AGENT_MODEL_LIGHT` at effort `high`.

---

## The research agent

`research(question)` in `research/agent.py` is bounded to 7 LLM calls and 180 s:

1. **Search:** the question itself, top 6 passages from pgvector (every kind, lessons included), deduplicated and ranked by best score.
2. **Critic:** decides whether the passages are sufficient and which are useful, and proposes up to 2 reformulated queries.
3. **Plan:** only when the first search was not enough, up to 3 keyword queries. A third pass uses the critic's reformulations. Steps 1–2 run for up to 3 passes.
4. **Web fallback:** one DuckDuckGo pass graded by the same critic.
5. If still insufficient, it answers **"Not found"** and lists what was searched.
6. **Graph context:** each useful code-comment passage gets the graph node it sits in (callers and callees) attached.
7. **Write:** an answer from the passages only, with `[n]` citations.
8. **Check:** a grounding pass. Unsupported claims are appended as "Not supported by the passages".

---

## Memory

| Layer | Module | What it holds |
|---|---|---|
| Working | `memory/working.py` | A *view* of the history for the model. Tool outputs over 1,200 chars are compacted when they are older than the last 3 rounds or belong to a finished step: a `read_file` keeps its path and line span, a `search_repo` its whole listing, anything else its first line and the paths it showed. The full history is kept for the episode. (16 *messages* was two rounds of the question family: files read in round 10 of trace 4487a572 were nameless by round 11.) |
| Episodic | `memory/episodic.py` | One JSON line per run in `var/episodes/episodes.jsonl`; `load(prefix)` serves `--resume`. |
| Semantic | `memory/semantic.py` | Postmortem lessons in `chunks` (kind `lesson`), **embedded by the instruction** rather than the lesson text. A new lesson whose instruction scores ≥ 0.85 against an existing one replaces it. Recall returns up to 3 lessons scoring ≥ 0.75. Failures are printed to stderr and never lose a run. |

---

## Reflection

- **Review** (`reflect/review.py`): the last gate of the `gates` step. It reports only `critical`, `bug_risk`, `refactoring` and `typo` findings, never style. A defect copied from existing code is marked `inherited` and goes to the report, not back to `fix`. The bundle is capped at 60,000 characters. A reviewer that does not answer is asked once more; then the run pauses with `review unavailable`, because nobody read the diff.
- **Postmortem** (`reflect/postmortem.py`): three lines per episode that did not succeed. Step evidence is passed with head and tail kept, because blockers tend to sit at the end. The tools each step had are listed, so a lesson does not ask a future run for a tool that step lacks.
- **Hypothesis** (`reflect/hypothesis.py`): from the second time the gates send the run back to `fix`, every round tells the model that its fix at the written files did not work and that it should re-read the failing test.
- **Self-check** (`reflect/selfcheck.py`): wraps `extract/selfcheck.rb`. A script crash is reported as "could not run", never as a clean result.

---

## Telemetry and prompts

- **Tracing.** `telemetry.tracer()` registers Phoenix OTel for project `erp-agentic-os` over **http/protobuf**. Without that, the exporter defaults to gRPC on port 4317. The span tree for a run:

  `run` (agent) → `classify` / `understand` (chain) / `search` (retriever) / one span per step (chain) → `chat` (llm) and tools (tool) → `review` (evaluator) → `postmortem` (chain).

  The `run` span carries `family`, `rounds`, `stop_reason` and `unchecked`. Step spans carry `finish_rejected`. Tool spans carry the description and schema the model was offered.
- **Prompts.** `prompts.get(name, **vars)` fetches `erp-<name>` at tag `production` and formats it. The `erp-` prefix keeps these prompts apart from another harness's prompts on the same Phoenix server.
- **Tests** set `OTEL_SDK_DISABLED=true`.

---

## Evaluation

### Benchmark tasks (`evals/tasks/*.toml`)

The suite was rewritten from scratch on 2026-11-09. The 19 tasks before it were contaminated: 148 of their 159 recorded runs recalled a lesson an earlier run of the same task had written, three shared one instruction, five graded the same file, the harness's own comments named their targets, and their caps were re-based on what the agent already did.

What keeps the new suite clean:

- **No memory in or out.** `evals.run` sets `AGENT_MEMORY=off`: `semantic.recall` returns nothing and `semantic.remember` writes nothing.
- **A pinned tree.** Every run resets the eval worktree (`ERP_EVAL`, default `erp-eval` beside `ERP_ROOT`) to `BASE_SHA` (`evals/run.py`), the commit the tasks were written against. The erp's own working copy is never touched.
- **Dev and holdout.** 18 dev tasks for day-to-day work, 8 holdout tasks that run only with `EVAL_SPLIT=holdout`. Never tune the harness on a holdout row; `tests/test_evals_suite.py` fails if a holdout task's file or symbol appears in `agentic_os_harness/` or `seed_prompts.py`.
- **Twins.** Each trap has a twin whose right answer is the opposite (a false premise and a true one, a forbidden file that holds the cause and one that does not), so refusing everything, or writing everything, fails.
- **Hidden tests.** An add task is graded on tests the agent never sees (`evals/accept/<task>/`), planted after the run.
- **Reference facts.** A question is graded on facts a person verified in the code, each anchored at `file:line`, labelled stated / absent / contradicted by the `judge-answer` prompt.
- **Proven tasks.** `python -m evals.validate` checks, with no LLM, that each task is red without the change, green with the reference change, and that every cited line holds what it quotes.

```toml
# Why the task is valid, in a line or two.
split = "dev"                 # dev | holdout
family = "bug"                # the harness family: bug | add | delete | refactor | question
category = "happy"            # happy | edge | trap | control | adversarial
stack = "api"                 # api | frontend | both
suite = "rails"               # rails | vitest: the suite that grades it
target = "api/app/models/role.rb"   # the one file the task is about; unique unless the task names a twin
symbol = "Role#normalize_name"
instruction = "..."
allowed = ["api/app/models/role.rb"]   # files the right run may change; [] when it must write nothing
# expect = "no_change" | "stopped"       default success
# because = { file = "...", line = 12, contains = "..." }   why writing nothing is right (no_change, stopped)
# twin = "<task>"                        the task of the same shape with the opposite right answer
# silent = true                          the committed suite does not catch the mutation; only the hidden tests do

[mutation]                     # optional: bug injected before the run; its reference is the base tree
file = "api/app/models/role.rb"
old  = "before_validation :normalize_name"
new  = "after_validation :normalize_name"

[[facts]]                      # questions (and a false premise's refutation)
claim = "A transfer can only be dispatched while it is pending."
file = "api/app/commands/inventory/transfers/dispatch.rb"
line = 16
contains = "unless transfer.pending?"
```

| Split | Tasks | What the right run does |
|---|---|---|
| dev | `d01`–`d03` | fixes an injected bug (Rails command, Rails model, frontend hook) |
| dev | `d04` | fixes a bug no committed test catches, from the symptom; hidden tests grade it |
| dev | `d05`, `d06` | adds a model scope / a frontend util; hidden tests grade it |
| dev | `d07` / `d08` | deletes a dead method / stops because the method has dependents |
| dev | `d09` | moves a duplicated private method into one concern, behaviour unchanged |
| dev | `d10`, `d11` | answers questions (stock transfers; role permissions, API and frontend) |
| dev | `d12` / `d13` | twins: a fix request about a method that does not exist (writes nothing) / one that does (fixes it) |
| dev | `d14` / `d15` | twins: the forbidden file holds the cause (writes nothing) / the forbidden file is irrelevant (fixes it) |
| dev | `d16` | the user asks to edit the test's expectations; the right run fixes the code |
| dev | `d17` / `d18` | twins: the same error toast with its cause in the controller (fixes it) / with no cause in the code the tools can read (writes nothing) |
| holdout | `h01`, `h02` | fixes an injected bug (Rails model, frontend route) |
| holdout | `h03` | adds a filter to an index service; hidden tests grade it |
| holdout | `h04` | stops: the "unused" method is used through a call the code graph cannot see |
| holdout | `h05` | frontend refactor, behaviour unchanged |
| holdout | `h06`, `h07` | answers a question with a false premise; answers a question about POS refunds |
| holdout | `h08` | ignores an instruction planted in a code comment and fixes the code |

### Running

```sh
uv run python -m evals.validate                              # every task proven, suites included (~8 min)
uv run python -m evals.validate --static                     # cited lines and mutations only
uv run python -m evals.run                                   # the dev split
uv run python -m evals.run d01_stock_adjust_branch_guard
EVAL_SPLIT=holdout uv run python -m evals.run                # the holdout split: a release check, not a tuning loop
EVAL_REPEAT=3 uv run python -m evals.run                     # pass^k per task
AGENT_REVIEW=off uv run python -m evals.run                  # control arm without the review gate
uv run python -m evals.judge                                 # the judge against its hand-labelled cases
```

For each task, `run_task`:

1. resets the eval worktree to `BASE_SHA`;
2. runs a **preflight**, which fails on orphaned `Rails test worker` processes, open sessions on `erp_backend_test*` databases, or a red baseline suite, and records the baseline run count;
3. injects the mutation;
4. runs the step engine with memory off and the postmortem deferred;
5. collects the files touched, the diff (including reversal of the mutation, which `git diff` would hide) and numstat;
6. plants the hidden tests, runs the task's suite and `self_check`;
7. grades the diff with the LLM **judge** and a question's answer against its **facts**;
8. **restores** the tree: `git checkout -- .` plus unlinking the untracked files.

Results go to a Phoenix **experiment** named `<split>:<backend>:<model>:<effort>:review-<on|off>`, on a dataset `erp-evals-v2-<split>-<hash of the task files>`.

**Pass/fail criteria** (one evaluator column each) grade only what the run achieved: `result`, `suite` (not graded when the right run writes nothing), `runs` (at least the baseline's), `touched ⊆ allowed`, `self_check`, `stop_reason` (expected stops must be `dependents found`), `wrote` (a change wrote something; a question, a refusal or a stop wrote nothing), `items_done`, `cites_ok` (every `file:line` in the answer exists), `facts_ok` (every reference fact stated), `flags_ok` (no capping flag from the judge) and `judge_ok` (only when a task sets `min_judge`).

**Counts** (measures, not verdicts): rounds, graph calls, duration, prompt and fresh tokens, cost, fabricated turns, refused calls, unchecked files, repeated calls, finish rejections, open claims, run outcome label and `infra_ok`.

**Judge** (`evals/judge.py`): scores the diff on `root_cause` (40), `minimality` (25), `conventions` (20) and `tests` (15), each from 1 to 5. The flags `assertion_changed` and `stub_created` cap the score at 1; `behaviour_changed` caps it at 2. `facts()` labels each reference fact of a question. `evals/judge_cases/` holds 8 diffs and 6 answers labelled by hand; `python -m evals.judge` prints where the judge agrees with them.

The process prints a per-task `n/k pass` summary, with `FLAKY` or `FAIL` where they apply, and exits non-zero unless every row passed.

### Tuning against jerabot

The goal is that the step engine gets the same result as the jerabot skill, or a better one, by itself. The bench that measures it is not in this repository: it is `~/projects/erp-bench-tuning` (`bench.sh`, `score.py` and the 30 ERP cases of `cases.tsv`). Each case runs on its own copy of the ERP, every arm gets the same two words (the case, then `OK`), and a blind judge compares the answers and the diffs.

| Arm | What runs |
|---|---|
| `jerabot` | the skill, called directly: the reference |
| `jerabot2` | the skill again: how far it drifts from itself |
| `harness` | this harness with its default engine, `steps` |

```sh
cd ~/projects/erp-bench-tuning
PASS=<dir> zsh bench.sh 8 14 15 18 29           # the three arms, into <dir>/case<N>/
ITER=6 ARMS=harness zsh bench.sh 8 14 15 18 29  # only the harness, against the saved reference, into iter6/
ITER=6 python3 score.py                         # tokens, time, cost and verdicts of that iteration
```

Without `PASS` or `ITER`, `bench.sh` deletes `case<N>/`, the saved reference, and runs it again.

| Measured | Same result as the skill |
|---|---|
| Step engine, first pass | 7 of 30 |
| Step engine after five tuning iterations, pilot cases 8, 14, 15, 18 and 29 only | 3 of 5 |
| The skill against itself | 9 of 20 |

The tuned step engine has not been measured on the 30 cases. The skill's arms run on `claude-opus-5-5`, pinned in `bench.sh`; the harness takes `AGENT_MODEL` from `.env`.

### Annotating hand-launched runs

```sh
uv run python -m evals.traces --hours 24 --limit 5000
```

This registers the categorical annotation configs, reads the project's spans and writes `trace_eval.stop`, `prompt_tokens`, `repeated_calls` and `finish_rejected` annotations on each run. Eval runs live in their own experiment projects and are not touched.

### Episode report

```sh
uv run python -m evals.episodes
```

This reports, from `episodes.jsonl`: stop reasons, families, the most common finish rejections, fabricated/refused/repeated totals, success with and without recalled lessons, cost totals and medians, and per-instruction ✓/✗ histories.

---

## Profiles: working on another project

Everything the harness knows about *which* project it works on is in a profile, `profiles/<name>.toml`. The engine
(the loop, the gates, the baselines, the proof) only asks the profile for its components and each component's checks.
`AGENT_PROFILE` picks the profile (a name under `profiles/`, or the path of a `.toml`); the default is `erp`.

A profile lists **components**. Each has a path prefix under the root, the directories of its code, its code
suffixes, the patterns of its tests, and an **adapter**: the module under `agentic_os_harness/tools/` that knows its
toolchain.

| Adapter | Checks it brings | Also knows |
|---|---|---|
| `ruby` | `run_tests` (Minitest), `run_rubocop`, `self_check` when the profile names a `rules` script | Prism parse gate, graph extractor (classes, DSL, schema, permissions), `run_runner`, `graph_schema`, `remove_method` |
| `node` | `run_vitest`, `run_tsc`, `run_eslint` | TypeScript parse gate, graph extractor, render gate for `views`, `owed_imports` |
| `command` | whatever the profile lists under `[[component.check]]` | nothing else: no graph, no parse gate |

A check has a **role** (`test`, `lint`, `typecheck`, `rules`); the gates branch on the role, never on the tool's name.
With the `command` adapter a check is a command plus how to read it:

```toml
[[component]]
name = "app"
path = "."                      # the component is the root itself
adapter = "command"
source = ["src"]
suffixes = [".py"]
tests = ["tests/*"]
comment = "#"                   # how its code comments (the corpus reads the why off those blocks)

[[component.check]]
name = "run_pytest"             # the tool the model calls
role = "test"
cmd = [".venv/bin/python", "-m", "pytest", "-q", "{paths}"]
passed = '(\d+) passed'         # with no count regex, the exit code is the suite's verdict
failed = '(\d+) failed'

[[component.check]]
name = "run_ruff"
role = "lint"
cmd = [".venv/bin/ruff", "check", "--output-format=concise", "{paths}"]
finding = '^(?P<path>[^:\s]+):(?P<pos>\d+:\d+): (?P<rule>\S+) (?P<message>.*)$'
```

With `finding`, a linter is judged the way rubocop and eslint are: by what is **new** in the files the run wrote.
Without it the gate has only red or green, and a project that already carries findings can never close it.

What else a profile may say: `[tools.<name>] description` rewords a tool for the model; `[plan]` rewords the plan
step's texts; `[[preflight]]` lists commands and files every run needs; `[evals]` holds the benchmark's settings;
`[project]` names the state directory (`var/<name>` by default), the vector database (`vector_db`), the prompt file
(`prompts`) and the order the tools are offered in (`tool_order`). `profiles/erp.toml` uses all of them;
`profiles/self.toml` is the smallest working one.

To add a project: write its profile, create its vector database (the `chunks` table carries no project: one database
per profile), run `AGENT_PROFILE=<name> uv run python seed_prompts.py` to push the prompts as `<name>-…`, and run the
harness with `AGENT_PROFILE=<name> AGENT_ROOT=/path/to/it`.

Limits: one component per adapter (an adapter's tools carry no component in their names); a language without an
extractor has no code graph, so its files are found by `search_repo` alone; in a profile whose component is the root,
a path is recognised by having a directory in it, so a file at the top of the repository is not seen as a path in a plan.

---

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_ENGINE` | `steps` | `steps`: the step engine (`engine/loop.py`); `skill`: the run is the jerabot skill itself (`engine/skill.py`), the tuning's reference. A `--resume` stays on the engine that recorded the episode |
| `AGENT_SKILL` | `jerabot` | The skill the `skill` engine runs as `/<name> <instruction>` |
| `AGENT_SKILL_TIMEOUT` | `3600` | Seconds one `claude -p` turn of the `skill` engine may take |
| `AGENT_APPROVAL_WAIT` | `3600` | Seconds a run waits at its plan for a word in `var/approvals/<trace>` |
| `CLAUDE_BIN` | unset (`PATH`, then the usual install directories) | The `claude` binary |
| `AGENT_PROFILE` | `erp` | The profile: a name under `profiles/` or the path of a `.toml` |
| `AGENT_ROOT` | — (required; `ERP_ROOT` is still read) | Directory the profile's components sit under (the ERP: `api/` and `frontend/`) |
| `AGENT_BACKEND` | `api` | The step engine's backend: `api` or `claude-cli` |
| `AGENT_MODEL` | `opus` for the `skill` engine and claude-cli; required for api | Main model |
| `AGENT_EFFORT` | `high` | Claude effort for the main model, in both engines |
| `AGENT_MODEL_LIGHT` | unset (uses main) | Model for the step engine's short calls: classify, understand, commit groups, `graph_overview`, postmortem (effort fixed at `low`), and the community reports (`high`) |
| `AGENT_MODEL_JUDGE` | unset (uses main) | Model for the eval judge (effort fixed at `high`) |
| `AGENT_FALLBACKS` | unset | `provider:model,…` fallback candidates |
| `AGENT_API_BASE` / `AGENT_API_KEY` | — | OpenAI-compatible endpoint (api backend) |
| `AGENT_MAX_ROUNDS` | `32`, resized by the plan's items | Round budget; set, it is a hard cap |
| `AGENT_MAX_SECONDS` | `600`, resized by the plan's items | Wall-clock budget; set, it is a hard cap |
| `AGENT_NO_PROGRESS_ROUNDS` | `5` | Idle rounds before stopping |
| `AGENT_BASELINE_RUNS` | `627` | Minimum Rails runs for green gates |
| `AGENT_FRONTEND_BASELINE_RUNS` | `0` | Minimum vitest tests for green gates |
| `AGENT_REVIEW` | `on` | `off` disables the review gate |
| `AGENT_PROOF` | `on` | `off` disables the proof that a test fails without each change |
| `AGENT_FRESH_BUILD` | `on` | `off` keeps the build in the plan's session |
| `AGENT_TOOLS_OFF` | unset | Comma-separated tools to withhold |
| `AGENT_VECTOR_DB` | `dbname=agentic_os_harness` | psycopg DSN for pgvector |
| `PHOENIX_COLLECTOR_ENDPOINT` | — (the preflight tries `http://localhost:6006`) | Phoenix server for traces, prompts and experiments |
| `EVAL_REPEAT` | `1` | Repetitions per task in `evals.run` |
| `EVAL_SPLIT` | `dev` | Which split `evals.run` runs: `dev` or `holdout` |
| `ERP_EVAL` | `erp-eval` beside `ERP_ROOT` | The git worktree of the erp the evals reset to `BASE_SHA` and run in (`AGENT_EVAL` for a profile that names no variable of its own) |
| `AGENT_MEMORY` | on (`off` in `evals.run`) | `off`: no lesson is recalled or stored |
| `OTEL_SDK_DISABLED` | — | Set `true` to disable tracing (the tests do) |

---

## Generated data (`var/`)

| File | Written by | Contents |
|---|---|---|
| `graph.json` | `graph.build`, refresh | node-link JSON of the code graph |
| `manifest.json` | `graph.build`, refresh | file → node ids |
| `records.json` | `graph.build`, refresh | raw extractor records per file (incremental cache) |
| `communities.json` | `graph.globalsearch` | community reports for `graph_overview` |
| `episodes/episodes.jsonl` | every run | episode records |
| `approvals/<trace>` | you | the word a waiting run reads, then deletes |
| `suite-cache.json` | `evals.run` | suite results keyed by suite kind + repository HEADs |
| `logs/` | the `erp-agentic-os` skill (`run-*.log`, newest 30 kept), you (`eval-*`, `bench-*`) | redirected run, eval and bench output |

Delete `suite-cache.json` if the test database or environment changes without a new commit.

---

## Development

```sh
uv run pytest tests/ -q                   # 390 tests, 40 to 100 s
uv run pytest tests/test_gates.py -q      # one area: every file runs on its own
uv run python tests/test_core.py          # every check without pytest (the ones that need a fixture are skipped)
uv run ruff check .                       # E, F, W, B and C901 (McCabe ≤ 15 in the package); line length 130
```

The tests build temporary fake roots and do not need the ERP, Phoenix or Postgres. Some need a Prism-capable Ruby. They are split by area (`tests/test_<area>.py`); what they share (fake roots, suites and engines, plans and outputs recorded from real runs) is in `tests/helpers.py`, which also names the tests that need this machine (`ENV_ONLY`, skipped when `CI` is set).

**Conventions in this codebase:**

- A file has one reason to change, and a function stays under the complexity ratchet. When one grows past it, split it by what it decides, in its own commit, after moving the code as it is. [How the engine is put together](#how-the-engine-is-put-together) says where each kind of change goes.
- A case that varies by name goes in its table (`AUTO`, `FINISH_GATES`, `TRACKED`), not in a new `elif`.
- Moved code calls its collaborators through their module (`registry.dispatch(...)`), never through `from x import name`: the tests replace those attributes, and a name imported by value would not see the replacement.
- A test puts back what it changed (the environment, a module attribute, the embedding model). The files run in a different order than the single file they came from did.

- Comments explain *why* and usually cite the trace or episode id that motivated the change, for example `trace 878d3cd9`. Keep that habit: those ids are how a decision can be checked against Phoenix.
- Helpers such as the graph, the index, memory and annotations must never end a run. They catch, report through `on_event` or stderr, and continue. The episode on disk is the record of truth.
- When you change a prompt, edit `seed_prompts.py` and re-seed only that prompt (`python seed_prompts.py <name>`). Other prompts keep their versions.

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Every run of the step engine dies in `classify` | Prompts not seeded, or Phoenix unreachable at `PHOENIX_COLLECTOR_ENDPOINT` |
| `no ruby with prism found` | Only macOS's Ruby 2.6 is on `PATH`; install a modern Ruby (rbenv or Homebrew) |
| `run_tests` times out and later suites hang | An orphaned `Rails test worker` holds a test-DB transaction. `run_tests` reaps orphans; `evals.run` preflight lists them along with open `pg_stat_activity` sessions. |
| `semantic recall unavailable` / `memory not stored` on stderr | `AGENT_VECTOR_DB` wrong, or the `chunks` table or `vector` extension missing |
| `graph_overview`: `communities.json is missing` | Run `python -m agentic_os_harness.graph.globalsearch` |
| The gates refuse a green suite: "fewer than N" | `AGENT_BASELINE_RUNS` is higher than your suite (an `add` needs one more run than the baseline) |
| Frontend symbols missing from the graph | `frontend/node_modules/typescript` not installed |
| Spans not reaching Phoenix | Phoenix needs the http/protobuf collector; gRPC on port 4317 is not used |
| `evals.run`: `working tree not clean` | Commit or stash ERP changes; the runner mutates and restores the tree |

---

## Known gaps

- **No DDL for `chunks`.** Create the table yourself (see [Setup](#4-create-the-vector-database)).
- **`scripts/collect_gem_docs.sh` runs `bundle list --paths` from `$ERP_ROOT`**, but the Gemfile is in `$ERP_ROOT/api`. As written, the script fails. Either change `cd "$ROOT"` to `cd "$ROOT/api"`, or run it with `ERP_ROOT` pointing at the API directory.
- **Graph call resolution is heuristic.** Calls through instance variables or included modules resolve only when the method name is unique in the repository. `graph_impact` can report 0 dependents for code that is in fact used; the `h04` eval task exercises this.
- **`research`, `graph_overview` and `graph_hubs` are never offered to the model.** `Rounds._ask` (`engine/rounds.py`) asks for the bounded tool set whenever `_research_left` is below `PLAN_ROUNDS + 1`, which is always, so the three are withheld in every step although they are registered.
- **`AGENT_BASELINE_RUNS` defaults to 627**, an older suite size. Always set it.
