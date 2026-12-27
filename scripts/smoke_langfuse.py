"""Check local Langfuse ingestion and private media from the host or agent container."""

import argparse
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import httpx
from langfuse import Langfuse, LangfuseMedia
from langfuse.api import MediaContentType


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-container", action="store_true", help="Use Docker DNS for Langfuse")
    args = parser.parse_args()
    with httpx.Client(timeout=15) as http:
        base_url = "http://localhost:3000"
        if args.in_container:
            from agent.config import load_config
            from agent.tracing import route_local_media

            cfg = load_config(Path("config.yaml")).langfuse
            base_url = cfg.host
            if cfg.media_internal_host:
                route_local_media(http, cfg.media_internal_host)
        check_ingestion(base_url, http)


def check_ingestion(base_url: str, http: httpx.Client) -> None:
    client = Langfuse(
        base_url=base_url,
        httpx_client=http,
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        environment="smoke-test",
        timeout=15,
    )
    if not client.auth_check():
        raise RuntimeError("Langfuse rejected the project keys")

    # Unique bytes force a real upload even when the project deduplicates media.
    content = f"Langfuse storage check {uuid4()}".encode()
    media = LangfuseMedia(content_bytes=content, content_type=MediaContentType.TEXT_PLAIN)
    with client.start_as_current_observation(
        name="dashboard-storage-check",
        as_type="generation",
        input={"attachment": media},
        usage_details={"input": 2, "output": 1},
    ) as generation:
        generation.update(output="ok")
    client.flush()

    # An accepted OTLP request alone does not prove that the worker read S3
    # and committed the observation to ClickHouse.
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        rows = client.api.observations.get_many(
            trace_id=generation.trace_id, fields="basic,io,usage"
        ).data
        row = next((item for item in rows if item.id == generation.id), None)
        if row is not None:
            break
        time.sleep(2)
    else:
        raise TimeoutError(f"Trace {generation.trace_id} never appeared in the observations API")

    usage = row.usage_details or {}
    if (usage.get("input"), usage.get("output")) != (2, 1):
        raise RuntimeError("Observation token counts differ from the submitted values")
    if not row.input:
        raise RuntimeError("Missing attachment in the stored input")
    reference = LangfuseMedia.parse_reference_string(json.loads(row.input)["attachment"])
    url = httpx.URL(client.api.media.get(reference["media_id"]).url)
    if url.host != "localhost" or url.port != 9090:
        raise RuntimeError("Signed media URL does not point to the published S3 endpoint")
    download = http.get(url)
    if not download.is_success or download.content != content:
        raise RuntimeError("Signed download did not return the uploaded bytes")
    if http.get(url.copy_with(query=None)).status_code != 403:
        raise RuntimeError("Expected SeaweedFS to reject unsigned media access")
    print(f"Verified trace {generation.trace_id}, usage and private media")


if __name__ == "__main__":
    main()
