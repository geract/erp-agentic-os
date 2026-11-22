import functools

from phoenix.client import Client
from phoenix.otel import register

from agentic_os_harness import layout

PROJECT = layout.profile().project.get("telemetry") or f"{layout.profile().name}-agentic-os"  # erp-agentic-os


# Lazy: load_env() must have set PHOENIX_COLLECTOR_ENDPOINT before the first span or request.
@functools.cache
def tracer():
    # http/protobuf: without it the exporter defaults to gRPC on :4317, which Phoenix does not serve here.
    return register(project_name=PROJECT, batch=True, protocol="http/protobuf").get_tracer("agentic_os_harness")


@functools.cache
def client() -> Client:
    return Client()
