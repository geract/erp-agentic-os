from agentic_os_harness import telemetry

TAG = "production"
# Phoenix names prompts globally and the Clifford harness already owns "system", "family-bug", ...
PREFIX = "erp-"


def get(name: str, **variables) -> str:
    version = telemetry.client().prompts.get(prompt_identifier=PREFIX + name, tag=TAG)
    content = version.format(variables=variables).messages[0]["content"]
    return content if isinstance(content, str) else "".join(b["text"] for b in content if b.get("type") == "text")
