from agentic_os_harness import layout, telemetry

TAG = "production"
# Phoenix names prompts globally and the Clifford harness already owns "system", "family-bug", ...: each project's
# carry its profile's name (erp-system).
PREFIX = layout.profile().project.get("prompt_prefix") or f"{layout.profile().name}-"


def variables() -> dict[str, str]:
    """What a prompt may name of the project it runs on: where it is, what it is, its components and their checks.
    ERP_ROOT is ROOT by the name the ERP's prompts, seeded before profiles existed, still use."""
    profile = layout.profile()
    try:
        root = layout.raw_root()
    except KeyError:  # nothing points at a project yet (seed_prompts reads the texts, no tree)
        root = ""
    parts = [f"{c.path + '/' if c.path else 'the repository'}: {c.options.get('summary') or c.adapter + ' toolchain'}"
             for c in layout.components()]
    gates = [f"{c.path or c.name}/: {', '.join(check.name for check in layout.checks(c.name))}"
             for c in layout.components() if layout.checks(c.name)]
    return {"ROOT": root, "ERP_ROOT": root,
            "PROJECT": profile.project.get("description") or f"the {profile.name} project",
            "LAYOUT": profile.project.get("layout") or "; ".join(parts) + ". Every path is relative to that root.",
            "SOURCE_DIRS": layout.listed(layout.dirs("source"), "or"),
            "GATES": "; ".join(gates) or "none declared",
            "SUITES": " or ".join(check.name for check in layout.checks(role="test")) or "the suite's tool"}


def get(name: str, **named) -> str:
    version = telemetry.client().prompts.get(prompt_identifier=PREFIX + name, tag=TAG)
    content = version.format(variables={**variables(), **named}).messages[0]["content"]
    return content if isinstance(content, str) else "".join(b["text"] for b in content if b.get("type") == "text")
