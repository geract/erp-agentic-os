"""The closed vocabularies the harness is annotated with.

loop.py ends a run with free text (budget.py:71-75, a finish_step verdict with paths and counts in
it); Phoenix aggregates labels. One annotation per dimension, a few outcomes each, and one
categorical config per dimension so the UI offers a human annotator the same words.
"""

# Why the run stopped: Engine._run / _run_step / BudgetTracker.exhausted, plus traces.py's "unfinished".
OUTCOMES = (
    ("completed", "completed"),
    ("verify red", "verify_red"),
    ("gates red", "gates_red"),  # the harness's own gate run after fix found a red suite; replan sends it back to fix
    ("finish rejected twice", "finish_rejected"),
    ("dependents found", "dependents_found"),
    ("test runner could not start", "runner_down"),
    ("no new evidence", "no_progress"),
    ("round budget", "round_budget"),
    ("wall-clock budget", "time_budget"),
    ("llm error", "llm_error"),
    ("interrupted", "interrupted"),
    ("unfinished", "unfinished"),
    ("awaiting approval", "planned"),  # the plan step of a writing family is done; --resume builds on
    ("paused", "paused"),  # the budget ran out with plan items pending; --resume continues at them
)
# Which finish_step gate refused, by the start of Engine._accept_finish's verdict.
GATES = (
    ("evidence must not be empty", "empty_evidence"),
    ("run the test suite first", "suite_not_run"),
    ("no file has been written yet", "no_write"),
    ("every item of this plan writes a file the instruction forbids", "plan_forbidden"),  # the wording until 2026-11-07
    ("the plan leaves its cause unproven", "cause_unproven"),  # since 2026-12-02: before no_change, which it may name
    ("no_change", "no_change_refused"),
    ("call git_status first", "status_not_run"),
    ("git_diff or read_file", "diff_not_read"),
    ("no commit has been made yet", "no_commit"),
    ("files reviewed but not committed", "uncommitted_reviewed"),
    ("no pull request opened yet", "no_pr"),
    ("run graph_impact", "impact_not_run"),
    ("graph_impact found dependents", "dependents_found"),
    ("cite a file you read outside test/", "cite_missing"),  # the wording until 2026-10, still in recorded episodes
    ("cite a file you read outside the tests", "cite_missing"),
    ("search_repo listed files", "surfaced_not_read"),  # the wording until 2026-11, still in recorded episodes
    ("search_repo or the graph listed files", "surfaced_not_read"),
    ("named in notes without being read", "dismissed_carries_term"),
    ("the plan edits files it has not read", "plan_edits_unread"),
    ("evidence must cite a file", "cite_missing"),
    ("run the test suite after the last write", "suite_stale"),
    ("the last test run is red", "suite_red"),
    ("the last test run must be green", "suite_red"),  # the wording until 2026-09, still in recorded episodes
    ("the last test run has", "suite_partial"),
    ("run rubocop", "rubocop_not_run"),  # the wording until 2026-11-08, still in recorded episodes
    ("run self_check", "self_check_not_run"),
    ("run run_vitest after the last write", "suite_stale"),
    ("the last vitest run is red", "suite_red"),
    ("the last vitest run has", "suite_partial"),
    ("run run_tsc", "tsc_not_run"),
    ("run run_eslint", "eslint_not_run"),
    # Since 2026-11-08 the gates name the finding, not an order for the verify step the model no longer has.
    ("rubocop:", "rubocop_new_offence"),
    ("self_check:", "self_check_red"),
    ("tsc:", "tsc_new_error"),
    ("eslint:", "eslint_new_error"),
    ("render test for", "render_test_missing"),
    ("the Ruby gates cannot see", "unchecked_files"),  # the wording until 2026-10
    ("the Ruby and TypeScript gates cannot see", "unchecked_files"),
    ("review found", "review_blocked"),
    ("this step's evidence is what the user reads", "report_shape"),
    ("plan items still pending", "items_pending"),
    ("the plan neither covers nor discards", "scope_uncovered"),
)
OTHER = "other"
ACCEPTED = "accepted"


def _label(table, text: str) -> str:
    return next((label for prefix, label in table if text.startswith(prefix)), OTHER)


def outcome(stop_reason: str) -> str:
    return _label(OUTCOMES, stop_reason)


def gate(verdict: str) -> str:
    return _label(GATES, verdict)


def _config(name: str, description: str, passing: str, table) -> dict:
    values = [{"label": label, "score": 1.0 if label == passing else 0.0}
              for label in dict.fromkeys([passing, *(label for _, label in table), OTHER])]
    return {"name": name, "type": "CATEGORICAL", "description": description,
            "optimization_direction": "MAXIMIZE", "values": values}


CONFIGS = [
    _config("trace_eval.stop", "Why the run stopped (evals/traces.py); the raw stop reason is the explanation.",
            "completed", OUTCOMES),
    _config("trace_eval.finish_rejected", "The finish_step gate that refused last; the score is how many refusals the run took.",
            ACCEPTED, GATES),
]


def register(client) -> list[str]:
    """Create or update the configs on the server; one word per config saying which."""
    # phoenix-client 3.5 has no annotation_configs resource; the REST route exists (GET/POST, PUT by id).
    http = client._http_client
    existing = {c["name"]: c for c in http.get("v1/annotation_configs").raise_for_status().json()["data"]}
    done = []
    for config in CONFIGS:
        found = existing.get(config["name"])
        if found is None:
            http.post("v1/annotation_configs", json=config).raise_for_status()
            done.append("created")
        elif {k: found.get(k) for k in config} != config:
            http.put(f"v1/annotation_configs/{found['id']}", json=config).raise_for_status()
            done.append("updated")
        else:
            done.append("kept")
    return done
