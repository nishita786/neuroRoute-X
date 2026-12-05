"""Standard-library-only HTTP server for the local demo.

Routes:

- ``GET /`` -> React production build when present, else the static demo UI
- ``GET /static/<file>`` -> legacy static assets
- ``GET /assets/<file>`` -> built frontend assets (when a build is present)
- ``GET /api/health`` -> process health
- ``GET /api/scenarios`` -> deterministic scenario catalog
- ``GET /api/evaluation`` -> read-only view over existing evaluation artifacts
- ``POST /api/run`` -> run one real adaptive episode on mock providers

The server is a thin adapter. It does not implement routing, budget,
challenge, or adaptive decision logic; those stay in the existing pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from neuroroute.demo.evaluation import EvaluationArtifactStore
from neuroroute.demo.providers import ProviderMode
from neuroroute.demo.service import (
    DEMO_MODE,
    DEMO_SCHEMA_VERSION,
    DemoError,
    DemoService,
    demo_scenarios,
)
from neuroroute.domain.enums import TaskType
from neuroroute.errors import ValidationError

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 1_000_000
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
STATIC_DIR = Path(__file__).with_name("static")
#: Vite production output. It is optional: when absent the Phase 5 static UI
#: remains available and the demo keeps working without a Node build.
WEB_DIR = Path(__file__).resolve().parents[3] / "frontend" / "dist"

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def default_web_dir() -> Path | None:
    """Return the built React app directory when it exists."""

    return WEB_DIR if (WEB_DIR / "index.html").is_file() else None


@dataclass(frozen=True, slots=True)
class DemoResponse:
    """One HTTP response produced by the application layer."""

    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes


class DemoApplication:
    """Pure-ish HTTP routing layer around :class:`DemoService`."""

    def __init__(
        self,
        *,
        service: DemoService | None = None,
        static_dir: Path | None = None,
        web_dir: Path | None = None,
        evaluation_store: EvaluationArtifactStore | None = None,
    ) -> None:
        self._service = DemoService() if service is None else service
        self._static_dir = (STATIC_DIR if static_dir is None else static_dir).resolve()
        # ``web_dir`` is opt-in so the Phase 5 static UI stays available and
        # existing callers/tests are unaffected. ``main`` opts in automatically
        # when a production build exists.
        self._web_dir = None if web_dir is None else Path(web_dir).resolve()
        self._evaluation = (
            EvaluationArtifactStore() if evaluation_store is None else evaluation_store
        )

    @property
    def service(self) -> DemoService:
        return self._service

    def handle(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> DemoResponse:
        del headers
        method_name = method.upper()
        parsed = urlsplit(raw_path)
        path = parsed.path

        if method_name == "GET":
            if path.startswith("/static/"):
                return self._serve_file(path[len("/static/") :])
            if path == "/api/health":
                return _json_response(
                    200,
                    {
                        "schema_version": DEMO_SCHEMA_VERSION,
                        "ok": True,
                        "mode": self._service.default_mode,
                        "mock_inference": self._service.default_provider == ProviderMode.MOCK.value,
                        "verification_profile": self._service.verification_profile,
                        "provider": self._service.provider_status(),
                        "orchestration": self._service.orchestration.to_dict(),
                        "frontend": self._frontend_status(),
                    },
                )
            if path == "/api/scenarios":
                return _json_response(
                    200,
                    _catalog_payload(self._service),
                )
            if path == "/api/evaluation":
                return self._evaluation_response(parsed.query)
            return self._serve_frontend(path)

        if method_name == "POST":
            if path == "/api/run":
                return self._run(body)
            return _error_response(404, "not_found", "route not found")

        return _error_response(405, "method_not_allowed", "method not allowed")

    def _run(self, body: bytes) -> DemoResponse:
        requested_provider: object = None
        try:
            payload = _decode_json_body(body)
            requested_provider = payload.get("provider")
            run_result = self._service.run(
                query=payload.get("query"),
                task_type=payload.get("task_type"),
                scenario_id=payload.get("scenario_id"),
                orchestration=payload.get("orchestration"),
                provider=payload.get("provider"),
            )
        except DemoError as exc:
            return _error_response(
                exc.status_code,
                exc.code,
                str(exc),
                mode=_error_mode(self._service, requested_provider),
                mock_inference=_error_mock_flag(self._service, requested_provider),
                limitations=self._service.limitations_for(
                    requested_provider if isinstance(requested_provider, str) else None
                ),
            )
        except ValidationError as exc:
            return _error_response(
                400,
                "validation_error",
                str(exc),
                mode=_error_mode(self._service, requested_provider),
                mock_inference=_error_mock_flag(self._service, requested_provider),
                limitations=self._service.limitations_for(
                    requested_provider if isinstance(requested_provider, str) else None
                ),
            )
        except Exception:  # noqa: BLE001 - HTTP boundary must not leak internals
            logger.exception("unexpected demo request failure")
            return _error_response(
                500,
                "internal_error",
                "demo request failed safely",
                mode=_error_mode(self._service, requested_provider),
                mock_inference=_error_mock_flag(self._service, requested_provider),
                limitations=self._service.limitations_for(
                    requested_provider if isinstance(requested_provider, str) else None
                ),
            )
        return _json_response(200, run_result)

    def _serve_frontend(self, path: str) -> DemoResponse:
        if path == "/api" or path.startswith("/api/"):
            return _error_response(404, "not_found", "route not found")
        if self._web_dir is not None:
            return self._serve_web(path)
        if path == "/":
            return self._serve_file("index.html")
        return _error_response(404, "not_found", "route not found")

    def _serve_web(self, path: str) -> DemoResponse:
        """Serve the Vite build with an index.html fallback for SPA routes.

        Missing files under ``/assets/`` (or any path with a suffix) return a
        real 404 instead of HTML, so a broken asset is never silently masked.
        """

        assert self._web_dir is not None
        if path in {"", "/"}:
            return self._serve_web_file("index.html")
        relative = path.lstrip("/")
        if relative.startswith("assets/") or Path(relative).suffix:
            return self._serve_web_file(relative)
        return self._serve_web_file("index.html")

    def _serve_web_file(self, relative_path: str) -> DemoResponse:
        assert self._web_dir is not None
        if not relative_path or relative_path.startswith("/"):
            return _error_response(404, "not_found", "static file not found")
        base = self._web_dir
        candidate = (base / relative_path).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            return _error_response(404, "not_found", "static file not found")
        if not candidate.is_file():
            return _error_response(404, "not_found", "static file not found")
        content_type = _CONTENT_TYPES.get(
            candidate.suffix.lower(),
            "application/octet-stream",
        )
        return DemoResponse(
            status=200,
            headers=(
                ("Content-Type", content_type),
                ("Cache-Control", "no-store"),
            ),
            body=candidate.read_bytes(),
        )

    def _evaluation_response(self, query: str) -> DemoResponse:
        selected = parse_qs(query).get("run", [None])[0]
        try:
            payload = self._evaluation.payload(run_id=selected)
        except ValidationError as exc:
            return _error_response(400, "invalid_evaluation_run", str(exc))
        return _json_response(200, payload)

    def _frontend_status(self) -> dict[str, Any]:
        built = self._web_dir is not None
        return {
            "built": built,
            "serving": "react" if built else "static",
        }

    def _serve_file(self, relative_path: str) -> DemoResponse:
        if not relative_path or relative_path.startswith("/"):
            return _error_response(404, "not_found", "static file not found")
        base = self._static_dir
        candidate = (base / relative_path).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            return _error_response(404, "not_found", "static file not found")
        if not candidate.is_file():
            return _error_response(404, "not_found", "static file not found")
        content_type = _CONTENT_TYPES.get(
            candidate.suffix.lower(),
            "application/octet-stream",
        )
        return DemoResponse(
            status=200,
            headers=(
                ("Content-Type", content_type),
                ("Cache-Control", "no-store"),
            ),
            body=candidate.read_bytes(),
        )


def _catalog_payload(service: DemoService) -> dict[str, Any]:
    return {
        "schema_version": DEMO_SCHEMA_VERSION,
        "mode": service.default_mode,
        "mock_inference": service.default_provider == ProviderMode.MOCK.value,
        "real_model_inference": False,
        "gemini_called": False,
        "candidate_code_executed": False,
        "billing_enabled": False,
        "verification_profile": service.verification_profile,
        "provider": service.provider_status(),
        "orchestration": service.orchestration.to_dict(),
        "scenarios": [scenario.to_dict() for scenario in demo_scenarios()],
        "checkers": {
            "math": service.checkers(TaskType.MATH),
            "code": service.checkers(TaskType.CODE),
        },
        "limitations": list(service.limitations),
    }


def _error_mode(service: DemoService, requested_provider: object) -> str:
    if requested_provider == ProviderMode.GEMINI.value:
        return "gemini_live"
    return service.default_mode


def _error_mock_flag(service: DemoService, requested_provider: object) -> bool:
    if requested_provider == ProviderMode.GEMINI.value:
        return False
    return service.default_provider == ProviderMode.MOCK.value


def _decode_json_body(body: bytes) -> dict[str, Any]:
    if len(body) > MAX_REQUEST_BYTES:
        raise DemoError("request body is too large", status_code=413, code="body_too_large")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DemoError("request body must be UTF-8 JSON", code="invalid_json") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DemoError("request body must be valid JSON", code="invalid_json") from exc
    if not isinstance(payload, dict):
        raise DemoError("request JSON must be an object", code="invalid_json")
    return payload


def _json_response(status: int, payload: Any) -> DemoResponse:
    body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return DemoResponse(
        status=status,
        headers=(
            ("Content-Type", "application/json; charset=utf-8"),
            ("Cache-Control", "no-store"),
        ),
        body=body,
    )


def _error_response(
    status: int,
    code: str,
    message: str,
    *,
    mode: str = DEMO_MODE,
    mock_inference: bool = True,
    limitations: Sequence[str] | None = None,
) -> DemoResponse:
    return _json_response(
        status,
        {
            "schema_version": DEMO_SCHEMA_VERSION,
            "ok": False,
            "mode": mode,
            "mock_inference": mock_inference,
            "error": {"code": code, "message": message},
            "limitations": list(limitations or ()),
        },
    )


class DemoRequestHandler(BaseHTTPRequestHandler):
    """Translate HTTP requests into :class:`DemoApplication` responses."""

    server: DemoHTTPServer

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        self._dispatch("GET", b"")

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            _send_response(self, _error_response(400, "invalid_content_length", "invalid length"))
            return
        if length < 0 or length > MAX_REQUEST_BYTES:
            _send_response(
                self,
                _error_response(413, "body_too_large", "request body is too large"),
            )
            return
        body = self.rfile.read(length)
        self._dispatch("POST", body)

    def _dispatch(self, method: str, body: bytes) -> None:
        try:
            response = self.server.application.handle(method, self.path, body)
        except Exception:  # noqa: BLE001 - last-resort HTTP safety boundary
            logger.exception("unhandled demo HTTP request")
            response = _error_response(500, "internal_error", "demo request failed safely")
        _send_response(self, response)

    def log_message(self, format: str, *args: object) -> None:
        logger.debug("demo http: " + format, *args)


def _send_response(handler: BaseHTTPRequestHandler, response: DemoResponse) -> None:
    handler.send_response(response.status)
    for name, value in response.headers:
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(response.body)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(response.body)


class DemoHTTPServer(ThreadingHTTPServer):
    """Threaded local server carrying the demo application."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler: type[DemoRequestHandler],
        application: DemoApplication,
    ) -> None:
        self.application = application
        super().__init__(server_address, request_handler)


def build_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    service: DemoService | None = None,
    static_dir: Path | None = None,
    web_dir: Path | None = None,
) -> DemoHTTPServer:
    """Create (but do not start) the local demo HTTP server."""

    application = DemoApplication(
        service=service,
        static_dir=static_dir,
        web_dir=web_dir,
    )
    return DemoHTTPServer((host, port), DemoRequestHandler, application)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local NeuroRoute-X demo.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--orchestration",
        choices=("coordinator", "langgraph"),
        default=None,
        help=(
            "Episode orchestration: the reference coordinator or the compiled "
            "LangGraph workflow. Defaults to NEUROROUTE_ORCHESTRATION, then "
            "langgraph with coordinator fallback."
        ),
    )
    parser.add_argument(
        "--web-dir",
        default=None,
        help=(
            "Directory containing a production frontend build. Defaults to "
            "frontend/dist when that build exists, otherwise the legacy static UI."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "gemini"),
        default=None,
        help=(
            "Default inference provider. Defaults to NEUROROUTE_PROVIDER, then "
            "mock. Gemini can also be selected per run in the dashboard."
        ),
    )
    parser.add_argument(
        "--verification-profile",
        choices=("untrusted", "trusted_exact"),
        default=None,
        help=(
            "Evidence authority profile. Defaults to "
            "NEUROROUTE_VERIFICATION_PROFILE, then untrusted (Phase 9 behavior). "
            "trusted_exact wires the trusted-exact projector into the live demo."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    service = DemoService(
        orchestration=args.orchestration,
        provider=args.provider,
        verification_profile=args.verification_profile,
    )
    web_dir = Path(args.web_dir).resolve() if args.web_dir else default_web_dir()
    server = build_server(args.host, args.port, service=service, web_dir=web_dir)
    url = f"http://{args.host}:{args.port}/"
    print(f"NeuroRoute-X demo: {url}")
    print(f"Default provider: {service.default_provider} ({service.default_mode})")
    print(f"Verification profile: {service.verification_profile}")
    print(f"Orchestration: {server.application.service.orchestration.effective}")
    gemini = next(
        provider
        for provider in service.provider_status()["providers"]
        if provider["mode"] == ProviderMode.GEMINI.value
    )
    if gemini["configured"]:
        print(f"Gemini: configured for {gemini['model']} (availability is not a call test)")
    else:
        print(f"Gemini: not configured ({gemini['reason']})")
    print("Frontend: " + ("React production build" if web_dir is not None else "legacy static UI"))
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
