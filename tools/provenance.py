"""Stdlib-only shared decoding controls, payload helpers, and run provenance.

Provides:
- Common CLI arguments (``--temperature``, ``--seed``, ``--allow-nondeterministic``)
  with deterministic defaults and validation.
- Request payload helpers for OpenAI-compatible (``/v1/chat/completions``) and
  Ollama (``/api/chat``, ``/api/generate`` ``options``) endpoints, plus explicit
  provider-capability fallback tracking when an endpoint rejects ``seed`` or
  ``temperature=0``.
- ``build_provenance()`` and SHA-256 / git SHA helpers for JSON-serializable
  run metadata.
- Public-repo hygiene redaction for URLs, credentials, headers, private
  hostnames/IPs, and local user paths.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import re
import subprocess
import urllib.parse
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

PROVENANCE_SCHEMA_VERSION = 1
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_SEED: int = 0
REDACTED = "[REDACTED]"

_AUTO_GIT_SHA = object()
_SUPPORTED_APIS = frozenset({"openai", "ollama"})
_SUPPORTED_DECODING_PARAMS = frozenset({"seed", "temperature"})
_CAPABILITY_FALLBACK_STATUS_CODES = frozenset({400, 422})
_HEX_40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_T = TypeVar("_T")

# Private, CGNAT, link-local, and IPv6 ULA ranges redacted for public-repo hygiene.
# RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24)
# and loopback (127.0.0.0/8, ::1) are deliberately excluded.
_PRIVATE_IP_NETWORKS = (
    ipaddress.IPv4Network((bytes((10, 0, 0, 0)), 8)),
    ipaddress.IPv4Network((bytes((172, 16, 0, 0)), 12)),
    ipaddress.IPv4Network((bytes((192, 168, 0, 0)), 16)),
    ipaddress.IPv4Network((bytes((100, 64, 0, 0)), 10)),
    ipaddress.IPv4Network((bytes((169, 254, 0, 0)), 16)),
    ipaddress.IPv6Network("fc00::/7"),
    ipaddress.IPv6Network("fe80::/10"),
)

_PRIVATE_HOST_SUFFIXES = (
    ".local",
    ".internal",
    ".lan",
    ".home",
    ".home.arpa",
    ".corp",
    ".intranet",
    ".localdomain",
    ".ts.net",
)

_SENSITIVE_EXACT_KEYS = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "x_api_key",
        "secret",
        "secret_key",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer_token",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "private_key",
        "cookie",
        "set_cookie",
    }
)

_SENSITIVE_KEY_SUFFIXES = (
    "_api_key",
    "_apikey",
    "_secret",
    "_secret_key",
    "_password",
    "_passwd",
    "_token",
    "_auth",
    "_authorization",
    "_credential",
    "_credentials",
    "_private_key",
)

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b((?:proxy-)?authorization\s*[:=]\s*)(?:(?:bearer|basic|token)\s+)?[^\s,;'\"]+"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_PROVIDER_CRED_RE = re.compile(
    r"\b(?:xox[baprs]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{36}|"
    r"sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16})\b"
)
_INLINE_CRED_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"]?)([^\s'\",;}{]+)(['\"]?)"
)
_BARE_PRIVATE_IPV4_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3})\b"
)
_BARE_PRIVATE_HOST_RE = re.compile(
    r"(?i)\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*"
    r"\.(?:ts\.net|tailnet\.[a-z0-9-]+|local|internal|lan|home(?:\.arpa)?|corp|intranet|localdomain)\b"
)
_UNIX_USER_PATH_RE = re.compile(r"(?i)(/(?:Users|home)/)([^/\s'\",;:]+)")
_WIN_USER_PATH_RE = re.compile(r"(?i)([A-Za-z]:[\\/]Users[\\/])([^\\/\s'\",;:]+)")

_UNSUPPORTED_PHRASE_RE = re.compile(
    r"(?i)\b(?:unsupported|not\s+supported|does\s+not\s+support|unknown|unrecognized|"
    r"unexpected|invalid|not\s+allowed|forbidden|extra\s+inputs?\s+are\s+not\s+permitted|"
    r"only\s+the\s+default)\b"
)
_SEED_WORD_RE = re.compile(r"(?i)\bseed\b")
_TEMP_WORD_RE = re.compile(r"(?i)\btemperature\b")


def _validate_temperature(temperature: float) -> float:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    value = float(temperature)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    return value


def _validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    return seed


def _parse_seed_arg(raw: str) -> int | None:
    text = raw.strip()
    if text.lower() in ("none", ""):
        return None
    try:
        return int(text, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid seed {raw!r}: expected an integer or 'none'") from exc


@dataclass(frozen=True)
class DecodingConfig:
    """Effective decoding settings and provider fallback status for a run."""

    temperature: float = DEFAULT_TEMPERATURE
    seed: int | None = DEFAULT_SEED
    allow_nondeterministic: bool = False
    seed_applied: bool = True
    temperature_applied: bool = True
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the decoding settings."""
        return {
            "temperature": self.temperature,
            "seed": self.seed,
            "allow_nondeterministic": self.allow_nondeterministic,
            "seed_applied": self.seed_applied,
            "temperature_applied": self.temperature_applied,
            "reason": self.reason,
        }


def make_decoding_config(
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
    allow_nondeterministic: bool = False,
) -> DecodingConfig:
    """Validate decoding controls and enforce deterministic defaults unless opted out."""
    temp_value = _validate_temperature(temperature)
    seed_value = _validate_seed(seed)
    allow = bool(allow_nondeterministic)
    if not allow:
        if temp_value != 0.0:
            raise ValueError(
                f"temperature={temp_value} is non-deterministic; pass --allow-nondeterministic to allow it"
            )
        if seed_value is None:
            raise ValueError(
                "seed=None is non-deterministic; provide a fixed --seed or pass --allow-nondeterministic"
            )
    return DecodingConfig(
        temperature=temp_value,
        seed=seed_value,
        allow_nondeterministic=allow,
        seed_applied=seed_value is not None,
        temperature_applied=True,
        reason=None,
    )


def add_decoding_args(
    parser: argparse.ArgumentParser,
    *,
    default_temperature: float = DEFAULT_TEMPERATURE,
    default_seed: int | None = DEFAULT_SEED,
) -> argparse.ArgumentParser:
    """Register shared ``--temperature``, ``--seed``, and ``--allow-nondeterministic`` flags."""
    parser.add_argument(
        "--temperature",
        type=float,
        default=default_temperature,
        help=f"Decoding temperature (default: {default_temperature}; non-zero requires --allow-nondeterministic).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_seed_arg,
        default=default_seed,
        help=f"Fixed decoding seed integer, or 'none' with --allow-nondeterministic (default: {default_seed}).",
    )
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        default=False,
        help="Explicitly permit non-zero temperature or an unset seed.",
    )
    return parser


def decoding_config_from_args(args: argparse.Namespace) -> DecodingConfig:
    """Extract and validate a ``DecodingConfig`` from parsed CLI arguments."""
    temperature = getattr(args, "temperature", DEFAULT_TEMPERATURE)
    seed = getattr(args, "seed", DEFAULT_SEED)
    allow = getattr(args, "allow_nondeterministic", False)
    return make_decoding_config(
        temperature=temperature,
        seed=seed,
        allow_nondeterministic=allow,
    )


def apply_openai_decoding(
    payload: Mapping[str, Any],
    decoding: DecodingConfig,
) -> dict[str, Any]:
    """Return a copy of an OpenAI-compatible request payload with decoding controls applied."""
    out = dict(payload)
    if decoding.temperature_applied:
        out["temperature"] = decoding.temperature
    else:
        out.pop("temperature", None)
    if decoding.seed_applied and decoding.seed is not None:
        out["seed"] = decoding.seed
    else:
        out.pop("seed", None)
    return out


def apply_ollama_decoding(
    payload: Mapping[str, Any],
    decoding: DecodingConfig,
) -> dict[str, Any]:
    """Return a copy of an Ollama request payload with decoding controls in ``options``."""
    out = dict(payload)
    raw_options = out.get("options")
    if raw_options is not None and not isinstance(raw_options, Mapping):
        raise TypeError(f"Ollama payload 'options' must be a mapping, got {type(raw_options).__name__}")
    options = dict(raw_options) if raw_options is not None else {}
    if decoding.temperature_applied:
        options["temperature"] = decoding.temperature
    else:
        options.pop("temperature", None)
    if decoding.seed_applied and decoding.seed is not None:
        options["seed"] = decoding.seed
    else:
        options.pop("seed", None)
    if options or raw_options is not None:
        out["options"] = options
    return out


def detect_unsupported_decoding_params(
    status_code: int | None,
    error_text: str,
) -> frozenset[str]:
    """Identify decoding parameters rejected by an endpoint from an HTTP error response."""
    if status_code is not None and status_code not in _CAPABILITY_FALLBACK_STATUS_CODES:
        return frozenset()
    if not error_text or not _UNSUPPORTED_PHRASE_RE.search(error_text):
        return frozenset()
    rejected: set[str] = set()
    if _SEED_WORD_RE.search(error_text):
        rejected.add("seed")
    if _TEMP_WORD_RE.search(error_text):
        rejected.add("temperature")
    return frozenset(rejected)


def degrade_decoding_config(
    decoding: DecodingConfig,
    *,
    unsupported_params: Collection[str],
    reason: str,
) -> DecodingConfig:
    """Return a degraded ``DecodingConfig`` omitting rejected parameters with a sanitized reason."""
    params = frozenset(unsupported_params)
    unknown = params - _SUPPORTED_DECODING_PARAMS
    if unknown:
        raise ValueError(f"unknown decoding parameter(s): {sorted(unknown)}")
    if not params:
        return decoding
    clean_reason = sanitize_text(reason).strip() or "provider rejected decoding parameter"
    combined_reason = f"{decoding.reason}; {clean_reason}" if decoding.reason else clean_reason
    return replace(
        decoding,
        seed_applied=False if "seed" in params else decoding.seed_applied,
        temperature_applied=False if "temperature" in params else decoding.temperature_applied,
        reason=combined_reason,
    )


def _extract_http_error_info(exc: Exception) -> tuple[int | None, str]:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        status_code = None
    body_text = ""
    if response is not None:
        resp_text = getattr(response, "text", None)
        if isinstance(resp_text, str):
            body_text = resp_text
    message = str(exc)
    combined = f"{message} {body_text}".strip() if body_text and body_text not in message else message
    return status_code, combined


def _apply_payload_for_api(
    payload: Mapping[str, Any],
    decoding: DecodingConfig,
    api: str,
) -> dict[str, Any]:
    if api == "openai":
        return apply_openai_decoding(payload, decoding)
    if api == "ollama":
        return apply_ollama_decoding(payload, decoding)
    raise ValueError(f"unsupported api {api!r}; expected one of {sorted(_SUPPORTED_APIS)}")


def call_with_decoding_fallback(
    send_fn: Callable[[dict[str, Any]], _T],
    payload: Mapping[str, Any],
    decoding: DecodingConfig,
    *,
    api: str = "openai",
    extract_error: Callable[[Exception], tuple[int | None, str]] | None = None,
) -> tuple[_T, DecodingConfig]:
    """Call ``send_fn`` and cleanly degrade if the endpoint rejects ``seed`` or ``temperature``."""
    if api not in _SUPPORTED_APIS:
        raise ValueError(f"unsupported api {api!r}; expected one of {sorted(_SUPPORTED_APIS)}")
    error_extractor = extract_error or _extract_http_error_info
    effective = decoding
    for _ in range(len(_SUPPORTED_DECODING_PARAMS) + 1):
        request_payload = _apply_payload_for_api(payload, effective, api)
        try:
            return send_fn(request_payload), effective
        except Exception as exc:
            status_code, error_text = error_extractor(exc)
            rejected = detect_unsupported_decoding_params(status_code, error_text)
            active = {
                name
                for name in rejected
                if (name == "seed" and effective.seed_applied)
                or (name == "temperature" and effective.temperature_applied)
            }
            if not active:
                raise
            summary = (
                f"HTTP {status_code}: {error_text[:200]}" if status_code is not None else error_text[:200]
            )
            effective = degrade_decoding_config(effective, unsupported_params=active, reason=summary)
    raise AssertionError("unreachable")  # pragma: no cover


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of UTF-8 encoded ``text``."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of the file at ``path``."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_json(value: Any) -> str:
    """Return the SHA-256 hex digest of a canonical JSON encoding of ``value``."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(encoded)


def utc_timestamp_iso(now: datetime | None = None) -> str:
    """Return an ISO-8601 UTC timestamp string ending in ``Z``."""
    dt = datetime.now(UTC) if now is None else now.astimezone(UTC)
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def resolve_git_sha(
    repo_dir: Path | str | None = None,
    *,
    timeout: float = 5.0,
) -> str | None:
    """Resolve the current git HEAD commit SHA, returning ``None`` if unavailable."""
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent.parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if _HEX_40_RE.fullmatch(sha) else None


def _is_private_ip(host: str) -> bool:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(addr in net for net in _PRIVATE_IP_NETWORKS)


def _is_private_hostname(host: str) -> bool:
    lowered = host.strip().lower().rstrip(".")
    if not lowered or lowered == "localhost":
        return False
    if _is_private_ip(lowered):
        return True
    if any(lowered.endswith(suffix) for suffix in _PRIVATE_HOST_SUFFIXES):
        return True
    return ".tailnet." in lowered


def _format_host_port(host: str, port: int | None) -> str:
    formatted = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{formatted}:{port}" if port is not None else formatted


def _sanitize_url_path(path: str) -> str:
    cleaned = _UNIX_USER_PATH_RE.sub(rf"\1{REDACTED}", path)
    cleaned = _WIN_USER_PATH_RE.sub(rf"\1{REDACTED}", cleaned)
    cleaned = _PROVIDER_CRED_RE.sub(REDACTED, cleaned)
    return cleaned


def sanitize_url(url: str) -> str:
    """Strip credentials, query strings, fragments, and private hosts/IPs from a URL."""
    stripped = url.strip()
    if not stripped:
        return ""
    try:
        parsed = urllib.parse.urlsplit(stripped)
    except ValueError:
        return stripped if REDACTED in stripped else REDACTED
    if not parsed.scheme or not parsed.netloc:
        return sanitize_text(stripped)
    hostname = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    safe_host = REDACTED if _is_private_hostname(hostname) else hostname
    netloc = _format_host_port(safe_host, port) if safe_host else ""
    safe_path = _sanitize_url_path(parsed.path)
    return urllib.parse.urlunsplit((parsed.scheme, netloc, safe_path, "", ""))


def sanitize_text(text: str) -> str:
    """Redact credentials, headers, private hosts/IPs, and local user paths from text."""
    result = _URL_RE.sub(lambda match: sanitize_url(match.group(0)), text)
    result = _AUTH_HEADER_RE.sub(rf"\1{REDACTED}", result)
    result = _BEARER_RE.sub(rf"\1 {REDACTED}", result)
    result = _PROVIDER_CRED_RE.sub(REDACTED, result)
    result = _INLINE_CRED_RE.sub(rf"\1{REDACTED}\3", result)
    result = _BARE_PRIVATE_IPV4_RE.sub(REDACTED, result)
    result = _BARE_PRIVATE_HOST_RE.sub(REDACTED, result)
    result = _UNIX_USER_PATH_RE.sub(rf"\1{REDACTED}", result)
    result = _WIN_USER_PATH_RE.sub(rf"\1{REDACTED}", result)
    return result


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized in _SENSITIVE_EXACT_KEYS:
        return True
    return any(normalized.endswith(suffix) for suffix in _SENSITIVE_KEY_SUFFIXES)


def sanitize_value(value: Any) -> Any:
    """Recursively sanitize nested metadata structures into JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return sanitize_text(str(value))
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str) and item is not None:
                sanitized[key_str] = REDACTED
            else:
                sanitized[key_str] = sanitize_value(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [sanitize_value(item) for item in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    return sanitize_text(str(value))


def build_provenance(
    *,
    suite: str,
    model: str,
    decoding: DecodingConfig | Mapping[str, Any],
    endpoint_url: str | None = None,
    corpus_sha256: str | None = None,
    prompt_sha256: str | None = None,
    runner_params: Mapping[str, Any] | None = None,
    assay_git_sha: str | None | object = _AUTO_GIT_SHA,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable, public-repo-safe top-level ``provenance`` dict."""
    resolved_sha: str | None
    if assay_git_sha is _AUTO_GIT_SHA:
        resolved_sha = resolve_git_sha()
    elif assay_git_sha is None or isinstance(assay_git_sha, str):
        resolved_sha = assay_git_sha
    else:
        raise TypeError(f"assay_git_sha must be a string or None, got {type(assay_git_sha).__name__}")

    decoding_dict = decoding.to_dict() if isinstance(decoding, DecodingConfig) else dict(decoding)

    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "suite": sanitize_text(suite),
        "timestamp_utc": timestamp_utc if timestamp_utc is not None else utc_timestamp_iso(),
        "assay_git_sha": resolved_sha,
        "model": sanitize_text(model),
        "endpoint": sanitize_url(endpoint_url) if endpoint_url is not None else None,
        "decoding": sanitize_value(decoding_dict),
        "corpus_sha256": corpus_sha256,
        "prompt_sha256": prompt_sha256,
        "runner_params": sanitize_value(runner_params) if runner_params is not None else {},
    }
