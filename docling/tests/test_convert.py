"""Offline tests for the PDF engine settings, native DOCX conversion and API errors."""

from __future__ import annotations

import io
from typing import Any

from converter import build_converter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
from docx import Document
from fastapi.testclient import TestClient
import main


def test_remote_pdf_engine_settings() -> None:
    url = "https://vision.example/v1/chat/completions"
    converter = build_converter(url, "test-model", timeout=42, api_key="test-key")
    options = converter.format_to_options[InputFormat.PDF].pipeline_options
    assert isinstance(options, VlmPipelineOptions)
    assert options.enable_remote_services
    assert isinstance(options.vlm_options, VlmConvertOptions)
    engine = options.vlm_options.engine_options
    assert isinstance(engine, ApiVlmEngineOptions)
    assert engine.engine_type == VlmEngineType.API
    assert str(engine.url) == url
    assert engine.params["model"] == "test-model"
    assert engine.headers == {"Authorization": "Bearer test-key"}
    assert engine.timeout == 42


def test_native_docx_conversion() -> None:
    document = Document()
    document.add_paragraph("Annual output rose.")
    upload = io.BytesIO()
    document.save(upload)
    with TestClient(main.app) as client:
        response = client.post("/convert", files={"file": ("report.docx", upload.getvalue())})
    assert response.status_code == 200
    assert "Annual output rose." in response.json()["markdown"]


class _FakeDocument:
    def export_to_markdown(self) -> str:
        return "# Heading\n\nconverted body"


class _FakeResult:
    document = _FakeDocument()


class _FakeConverter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def convert(self, stream: Any) -> _FakeResult:
        self.calls.append(stream.name)
        return _FakeResult()


def _client(converter: Any) -> TestClient:
    client = TestClient(main.app)
    client.__enter__()  # run lifespan (builds the real converter), then override it
    main.app.state.converter = converter
    return client


def test_health_and_formats() -> None:
    client = _client(_FakeConverter())
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/formats").json() == {"formats": [".docx", ".pdf", ".pptx", ".xlsx"]}
    client.__exit__(None, None, None)


def test_convert_office_document_returns_markdown() -> None:
    fake = _FakeConverter()
    client = _client(fake)
    resp = client.post(
        "/convert",
        files={
            "file": ("report.docx", io.BytesIO(b"PK\x03\x04payload"), "application/octet-stream")
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["markdown"] == "# Heading\n\nconverted body"
    assert body["filename"] == "report.docx"
    assert body["format"] == "docx"
    assert fake.calls == ["report.docx"]
    client.__exit__(None, None, None)


def test_convert_rejects_unsupported_extension() -> None:
    client = _client(_FakeConverter())
    resp = client.post(
        "/convert",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 415
    client.__exit__(None, None, None)


def test_convert_rejects_empty_upload() -> None:
    client = _client(_FakeConverter())
    resp = client.post(
        "/convert",
        files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
    )
    assert resp.status_code == 400
    client.__exit__(None, None, None)


def test_convert_maps_converter_failure_to_502() -> None:
    class _Boom:
        def convert(self, stream: Any) -> Any:
            raise RuntimeError("VLM unreachable")

    client = _client(_Boom())
    resp = client.post(
        "/convert",
        files={"file": ("doc.pdf", io.BytesIO(b"%PDF-1.4 body"), "application/pdf")},
    )
    assert resp.status_code == 502
    client.__exit__(None, None, None)
