"""The tool calls a model writes as text, read back as calls: the claude CLI has no native tools, and each model falls
back to a syntax of its own. Nothing here knows the run: a reply's text goes in, (name, json arguments) come out."""
import json
import re

from agentic_os_harness.engine import planner
from agentic_os_harness.tools import registry


# Llama sometimes writes the call as text instead of a structured tool_call.
TEXT_CALL = re.compile(r"<function=(\w+)>?(\{.*?\})>?</function>", re.DOTALL)
# A reply with no call this long, in a step whose evidence is prose, is the evidence: trace ae0fdf38 R6 (4,581
# characters of answer) and 3a54c670 R12/R15 each paid a round for the nudge and then sent the same text as finish_step.
PROSE_ANSWER = 400


def prose_finish(step, family: str, content: str) -> list | None:
    """The finish_step call a long prose reply stands for, in the plan step of a writing family and in a
    question's locate; None when the reply is short or carries a broken call (the nudge then says which)."""
    if "<function=" in content or len(content) < PROSE_ANSWER:
        return None
    if step.name != planner.PLAN_STEP.get(family) and (family, step.name) != ("question", "locate"):
        return None
    return [{"id": "text_0", "type": "function",
             "function": {"name": "finish_step", "arguments": json.dumps({"evidence": content})}}]


# The model sometimes closes a string argument late: {"path": "a.rb\",\"start_line\":120}. Run e6ff15da lost two rounds.
SPILLED = re.compile(r'^(.*?)","(\w+)":(.*)$', re.S)
# Sonnet on the claude CLI (no native tools) falls back to its own syntax: <invoke name="x"><parameter name="k">v
# </parameter></invoke>, or <function=x> with the same <parameter> tags. Trace 0d3684f7 wrote 8 of its 28 rounds
# that way; none was executed, each was answered with a nudge and re-read 34-69k cached tokens.
TAG_CALL = re.compile(r'<(?:invoke name="|function=)(\w+)"?>(.*?)</(?:invoke|function)>', re.DOTALL)
PARAMETER = re.compile(r'<parameter name="(\w+)">(.*?)</parameter>', re.DOTALL)
# And the cross of both: `<function=finish_step{"evidence":"…"</parameter><parameter name="notes">…</parameter></function>`
# (round 7 of the same trace, a 4,524-character diagnosis written twice).
HYBRID_CALL = re.compile(r'<function=(\w+)\{"(\w+)":\s*"(.*?)"?\s*</parameter>(.*?)</(?:invoke|function)>', re.DOTALL)
# And as an XML tag with attributes: `<function=read_file path="api/x.rb" start_line="170"></function>` (trace 27223ec6
# wrote fifteen calls that way in one round; none was executed).
ATTR_CALL = re.compile(r'<function=(\w+)((?:\s+\w+="(?:[^"\\]|\\.)*")+)\s*>\s*</function>')
ATTRIBUTE = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def text_calls(content: str) -> list[tuple[str, str]]:
    """(name, json arguments) of every call written as text, in either syntax the model uses."""
    calls = TEXT_CALL.findall(content)
    if calls:
        return calls
    # d06 of experiment 32 wrote the arguments as a JSON object inside the tag: no <parameter> to find, and list_files
    # ran four times with no path before the run stopped for lack of evidence.
    tagged = [(name, PARAMETER.findall(body) or list(json_object(body).items())) for name, body in TAG_CALL.findall(content)]
    for name, key, value, body in HYBRID_CALL.findall(content):
        try:
            value = json.loads(f'"{value}"')  # the first value was started as a JSON string: \n is a newline
        except ValueError:
            pass
        tagged.append((name, [(key, value)] + PARAMETER.findall(body)))
    tagged += [(name, ATTRIBUTE.findall(attributes)) for name, attributes in ATTR_CALL.findall(content)]
    for name, parameters in tagged:
        schema = (registry.SPECS.get(name) or registry.FINISH_STEP["function"]).get("parameters", {})
        # `<function=run_vitest></function>` is the whole call of a tool that takes nothing: four episodes of
        # experiment 49 lost a round each when it was dropped as broken and the model saw "no result came back".
        if not parameters and (schema.get("required") or name not in registry.SPECS):
            continue
        spec = schema.get("properties", {})
        args = {}
        for key, value in parameters:
            kind = (spec.get(key) or {}).get("type")
            try:
                args[key] = (value if not isinstance(value, str) else int(value) if kind == "integer"
                             else json.loads(value) if kind == "array" else value)
            except ValueError:
                args[key] = value
        calls.append((name, json.dumps(args)))
    return calls


def json_object(body: str) -> dict:
    """The body of a tagged call when it is a JSON object, else {}."""
    try:
        found = json.loads(body.strip())
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def repair_args(args):
    """The arguments a late-closed string swallowed, put back where they belong; anything else as it came."""
    if not isinstance(args, dict):
        return args
    for key, value in args.items():
        spilled = SPILLED.match(value) if isinstance(value, str) else None
        if spilled:
            tail = spilled.group(3).rstrip().removesuffix("}")
            try:
                return {**args, key: spilled.group(1), **json.loads(f'{{"{spilled.group(2)}":{tail}}}')}
            except ValueError:
                return args
    return args


def subject_of(args: dict) -> str:
    """What a call was about, for the event line and the compacted view: the first argument that names a thing."""
    if args.get("pattern") and args.get("path"):
        # search_repo with a path: the path alone printed eight searches of run 089f42c5 without what they looked for.
        return f"{args['pattern']} in {args['path']}"
    return next((str(args[k]) for k in ("path", "pattern", "name", "question", "table", "subject", "paths")
                 if args.get(k)), "")
