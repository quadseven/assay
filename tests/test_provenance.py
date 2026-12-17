"""Unit tests for shared decoding controls and run provenance (tools/provenance.py)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import provenance


class _FakeHttpError(RuntimeError):
    """Minimal HTTP error stub for testing provider-capability fallback without httpx."""

    def __init__(self, status_code: int, message: str, *, body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = type("_Resp", (), {"status_code": status_code, "text": body})()


class DecodingCliHelpersTest(unittest.TestCase):
    def test_defaults_are_deterministic(self) -> None:
        parser = provenance.add_decoding_args(argparse.ArgumentParser())
        args = parser.parse_args([])
        cfg = provenance.decoding_config_from_args(args)

        self.assertEqual(cfg.temperature, provenance.DEFAULT_TEMPERATURE)
        self.assertEqual(cfg.seed, provenance.DEFAULT_SEED)
        self.assertFalse(cfg.allow_nondeterministic)
        self.assertTrue(cfg.seed_applied)
        self.assertTrue(cfg.temperature_applied)
        self.assertIsNone(cfg.reason)

    def test_explicit_fixed_seed_at_zero_temperature_is_allowed(self) -> None:
        parser = provenance.add_decoding_args(argparse.ArgumentParser())
        args = parser.parse_args(["--temperature", "0", "--seed", "42"])
        cfg = provenance.decoding_config_from_args(args)

        self.assertEqual(cfg.temperature, 0.0)
        self.assertEqual(cfg.seed, 42)
        self.assertTrue(cfg.seed_applied)

    def test_nonzero_temperature_rejected_without_opt_in(self) -> None:
        parser = provenance.add_decoding_args(argparse.ArgumentParser())
        args = parser.parse_args(["--temperature", "0.7"])

        with self.assertRaisesRegex(ValueError, "--allow-nondeterministic"):
            provenance.decoding_config_from_args(args)

    def test_unset_seed_rejected_without_opt_in(self) -> None:
        parser = provenance.add_decoding_args(argparse.ArgumentParser())
        args = parser.parse_args(["--seed", "none"])

        with self.assertRaisesRegex(ValueError, "--allow-nondeterministic"):
            provenance.decoding_config_from_args(args)

    def test_allow_nondeterministic_permits_nonzero_temp_and_unset_seed(self) -> None:
        parser = provenance.add_decoding_args(argparse.ArgumentParser())
        args = parser.parse_args(["--temperature", "0.6", "--seed", "none", "--allow-nondeterministic"])
        cfg = provenance.decoding_config_from_args(args)

        self.assertEqual(cfg.temperature, 0.6)
        self.assertIsNone(cfg.seed)
        self.assertTrue(cfg.allow_nondeterministic)
        self.assertFalse(cfg.seed_applied)
        self.assertTrue(cfg.temperature_applied)

    def test_rejects_invalid_temperature_and_seed_values(self) -> None:
        for bad_temp in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(bad_temp=bad_temp):
                with self.assertRaises(ValueError):
                    provenance.make_decoding_config(temperature=bad_temp, allow_nondeterministic=True)

        with self.assertRaises(ValueError):
            provenance.make_decoding_config(seed=True, allow_nondeterministic=True)


class PayloadInjectionAndFallbackTest(unittest.TestCase):
    def test_openai_payload_injection_does_not_mutate_caller_dict(self) -> None:
        original = {"model": "example-model", "messages": [{"role": "user", "content": "hi"}]}
        cfg = provenance.make_decoding_config(temperature=0.0, seed=7)

        updated = provenance.apply_openai_decoding(original, cfg)

        self.assertEqual(updated["temperature"], 0.0)
        self.assertEqual(updated["seed"], 7)
        self.assertNotIn("temperature", original)
        self.assertNotIn("seed", original)

    def test_openai_payload_omits_degraded_params(self) -> None:
        original = {"model": "example-model", "temperature": 0.5, "seed": 99}
        cfg = provenance.degrade_decoding_config(
            provenance.make_decoding_config(),
            unsupported_params={"seed", "temperature"},
            reason="provider rejects seed and temperature",
        )

        updated = provenance.apply_openai_decoding(original, cfg)

        self.assertNotIn("seed", updated)
        self.assertNotIn("temperature", updated)
        self.assertEqual(original["seed"], 99)

    def test_ollama_payload_injection_preserves_caller_dict_and_options(self) -> None:
        original_options = {"num_predict": 256}
        original = {"model": "llama3.2:3b", "prompt": "hello", "options": original_options}
        cfg = provenance.make_decoding_config(temperature=0.0, seed=11)

        updated = provenance.apply_ollama_decoding(original, cfg)

        self.assertEqual(updated["options"], {"num_predict": 256, "temperature": 0.0, "seed": 11})
        self.assertEqual(original_options, {"num_predict": 256})
        self.assertIsNot(updated["options"], original_options)

    def test_ollama_payload_creates_options_when_absent_and_validates_type(self) -> None:
        cfg = provenance.make_decoding_config(temperature=0.0, seed=5)
        updated = provenance.apply_ollama_decoding({"model": "llama3.2:3b"}, cfg)
        self.assertEqual(updated["options"], {"temperature": 0.0, "seed": 5})

        with self.assertRaises(TypeError):
            provenance.apply_ollama_decoding({"model": "llama3.2:3b", "options": "bad"}, cfg)

    def test_call_with_fallback_omits_unsupported_seed_on_openai(self) -> None:
        seen_payloads: list[dict[str, object]] = []

        def fake_send(payload: dict[str, object]) -> dict[str, object]:
            seen_payloads.append(dict(payload))
            if "seed" in payload:
                raise _FakeHttpError(400, "HTTP 400: Unsupported parameter: 'seed'")
            return {"ok": True}

        cfg = provenance.make_decoding_config(temperature=0.0, seed=42)
        response, effective = provenance.call_with_decoding_fallback(
            fake_send,
            {"model": "example-model", "messages": []},
            cfg,
            api="openai",
        )

        self.assertEqual(response, {"ok": True})
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("seed", seen_payloads[0])
        self.assertNotIn("seed", seen_payloads[1])
        self.assertEqual(seen_payloads[1]["temperature"], 0.0)
        self.assertFalse(effective.seed_applied)
        self.assertTrue(effective.temperature_applied)
        self.assertIsNotNone(effective.reason)
        self.assertIn("seed", effective.reason or "")

    def test_call_with_fallback_handles_sequential_seed_and_temperature_rejection_on_ollama(self) -> None:
        seen_options: list[dict[str, object]] = []

        def fake_send(payload: dict[str, object]) -> dict[str, object]:
            opts = dict(payload.get("options", {}))
            seen_options.append(opts)
            if "seed" in opts:
                raise _FakeHttpError(422, "extra inputs are not permitted: seed")
            if "temperature" in opts:
                raise _FakeHttpError(
                    400,
                    "Unsupported value: 'temperature' does not support 0.0. Only the default (1) value is supported.",
                )
            return {"response": "done"}

        cfg = provenance.make_decoding_config(temperature=0.0, seed=0)
        response, effective = provenance.call_with_decoding_fallback(
            fake_send,
            {"model": "example-model", "options": {"num_predict": 128}},
            cfg,
            api="ollama",
        )

        self.assertEqual(response, {"response": "done"})
        self.assertEqual(len(seen_options), 3)
        self.assertEqual(seen_options[-1], {"num_predict": 128})
        self.assertFalse(effective.seed_applied)
        self.assertFalse(effective.temperature_applied)
        self.assertIn("seed", effective.reason or "")
        self.assertIn("temperature", effective.reason or "")

    def test_call_with_fallback_reraises_non_decoding_and_server_errors(self) -> None:
        cfg = provenance.make_decoding_config()

        def server_error(_payload: dict[str, object]) -> dict[str, object]:
            raise _FakeHttpError(500, "internal error mentioning unsupported seed")

        with self.assertRaises(_FakeHttpError):
            provenance.call_with_decoding_fallback(server_error, {"model": "m"}, cfg)

        def unrelated_400(_payload: dict[str, object]) -> dict[str, object]:
            raise _FakeHttpError(400, "model not found")

        with self.assertRaises(_FakeHttpError):
            provenance.call_with_decoding_fallback(unrelated_400, {"model": "m"}, cfg)

    def test_fallback_reason_is_sanitized(self) -> None:
        private_host = ".".join(("node", "internal"))
        fake_key = "sk-" + "z" * 28

        def failing_send(payload: dict[str, object]) -> dict[str, object]:
            if "seed" in payload:
                raise _FakeHttpError(
                    400,
                    f"Unsupported parameter seed at http://{private_host}:8000/v1 key={fake_key}",
                )
            return {"ok": True}

        _, effective = provenance.call_with_decoding_fallback(
            failing_send,
            {"model": "m"},
            provenance.make_decoding_config(),
        )
        self.assertIsNotNone(effective.reason)
        self.assertNotIn(private_host, effective.reason or "")
        self.assertNotIn(fake_key, effective.reason or "")


class BuildProvenanceAndHashingTest(unittest.TestCase):
    def test_sha256_helpers(self) -> None:
        raw = b"assay provenance test payload"
        expected = hashlib.sha256(raw).hexdigest()

        self.assertEqual(provenance.sha256_bytes(raw), expected)
        self.assertEqual(provenance.sha256_text(raw.decode("utf-8")), expected)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_bytes(raw)
            self.assertEqual(provenance.sha256_file(path), expected)

        self.assertEqual(
            provenance.sha256_json({"b": 2, "a": 1}),
            provenance.sha256_json({"a": 1, "b": 2}),
        )

    def test_resolve_git_sha_returns_hex_or_none_on_failure(self) -> None:
        fake_sha = "a" * 40
        ok_proc = subprocess.CompletedProcess(args=["git"], returncode=0, stdout=f"{fake_sha}\n", stderr="")
        with mock.patch.object(provenance.subprocess, "run", return_value=ok_proc):
            self.assertEqual(provenance.resolve_git_sha(), fake_sha)

        with mock.patch.object(provenance.subprocess, "run", side_effect=FileNotFoundError("no git")):
            self.assertIsNone(provenance.resolve_git_sha())

        bad_proc = subprocess.CompletedProcess(args=["git"], returncode=128, stdout="", stderr="not a repo")
        with mock.patch.object(provenance.subprocess, "run", return_value=bad_proc):
            self.assertIsNone(provenance.resolve_git_sha())

    def test_build_provenance_schema_and_json_roundtrip(self) -> None:
        ts = provenance.utc_timestamp_iso(datetime(2026, 12, 17, 14, 30, 0, tzinfo=UTC))
        cfg = provenance.make_decoding_config(temperature=0.0, seed=0)
        prompt_hash = provenance.sha256_text("extract macros")
        corpus_hash = provenance.sha256_bytes(b"corpus-v1")

        record = provenance.build_provenance(
            suite="nutrition",
            model="llama3.2:3b",
            decoding=cfg,
            endpoint_url="https://api.example.com/v1/chat/completions",
            corpus_sha256=corpus_hash,
            prompt_sha256=prompt_hash,
            runner_params={"max_tokens": 512, "context_tokens": 24576, "workers": 4},
            assay_git_sha="b" * 40,
            timestamp_utc=ts,
        )

        roundtripped = json.loads(json.dumps(record))
        self.assertEqual(roundtripped["schema_version"], provenance.PROVENANCE_SCHEMA_VERSION)
        self.assertEqual(roundtripped["suite"], "nutrition")
        self.assertEqual(roundtripped["timestamp_utc"], "2026-12-17T14:30:00Z")
        self.assertEqual(roundtripped["assay_git_sha"], "b" * 40)
        self.assertEqual(roundtripped["model"], "llama3.2:3b")
        self.assertEqual(roundtripped["endpoint"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(roundtripped["decoding"], cfg.to_dict())
        self.assertEqual(roundtripped["corpus_sha256"], corpus_hash)
        self.assertEqual(roundtripped["prompt_sha256"], prompt_hash)
        self.assertEqual(
            roundtripped["runner_params"],
            {"max_tokens": 512, "context_tokens": 24576, "workers": 4},
        )


class RedactionHygieneTest(unittest.TestCase):
    def test_sanitize_url_strips_userinfo_query_fragment_and_private_hosts(self) -> None:
        rfc1918_10 = ".".join(("10", "20", "30", "40"))
        rfc1918_192 = ".".join(("192", "168", "1", "50"))
        rfc1918_172 = ".".join(("172", "16", "0", "9"))
        cgnat_ip = ".".join(("100", "64", "12", "34"))
        tailnet = ".".join(("gpu-box", "ts", "net"))
        internal = ".".join(("inference", "internal"))
        local_host = ".".join(("workstation", "local"))

        cases = [
            (
                "https://" + "demo-user:demo-pass" + "@" + "api.example.com:8443/v1/chat?api_key=xyz#frag",
                "https://api.example.com:8443/v1/chat",
            ),
            (
                f"http://{rfc1918_10}:8000/v1/chat/completions?k=1",
                f"http://{provenance.REDACTED}:8000/v1/chat/completions",
            ),
            (
                f"http://{rfc1918_192}:11434/api/chat",
                f"http://{provenance.REDACTED}:11434/api/chat",
            ),
            (
                f"http://{rfc1918_172}:8080/v1",
                f"http://{provenance.REDACTED}:8080/v1",
            ),
            (
                f"http://{cgnat_ip}:11434/api/generate",
                f"http://{provenance.REDACTED}:11434/api/generate",
            ),
            (
                f"https://{tailnet}:8443/v1/chat",
                f"https://{provenance.REDACTED}:8443/v1/chat",
            ),
            (
                f"http://{internal}/v1",
                f"http://{provenance.REDACTED}/v1",
            ),
            (
                f"http://{local_host}:11434/api/chat",
                f"http://{provenance.REDACTED}:11434/api/chat",
            ),
            (
                "http://[fc00::1]:8000/v1",
                f"http://{provenance.REDACTED}:8000/v1",
            ),
        ]

        for raw_url, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(provenance.sanitize_url(raw_url), expected)

    def test_sanitize_url_preserves_public_doc_examples_and_localhost(self) -> None:
        safe_urls = [
            "https://example.com/v1/chat/completions",
            "http://192.0.2.10:8000/v1/chat/completions",
            "http://198.51.100.25:11434/api/chat",
            "http://localhost:11434/api/chat",
            "http://127.0.0.1:8000/v1",
            "http://[::1]:11434/api/chat",
        ]
        for url in safe_urls:
            with self.subTest(url=url):
                self.assertEqual(provenance.sanitize_url(url), url)

    def test_sanitize_text_redacts_paths_headers_tokens_and_private_addrs(self) -> None:
        mac_path = "/" + "/".join(("Users", "operator", "src", "corpus.parquet"))
        linux_path = "/" + "/".join(("home", "operator", "data", "run.json"))
        win_path = "C:\\" + "\\".join(("Users", "operator", "data", "run.json"))
        fake_sk = "sk-" + "a" * 34
        fake_gh = "ghp_" + "b" * 36
        private_ip = ".".join(("10", "0", "1", "9"))
        tailnet_host = ".".join(("node", "ts", "net"))

        raw = (
            f"Authorization: Bearer {fake_sk} "
            f"gh={fake_gh} "
            f"host={private_ip} "
            f"tn={tailnet_host} "
            f"mac={mac_path} "
            f"linux={linux_path} "
            f"win={win_path}"
        )
        cleaned = provenance.sanitize_text(raw)

        for secret in ("operator", fake_sk, fake_gh, private_ip, tailnet_host):
            self.assertNotIn(secret, cleaned)
        self.assertIn(f"/Users/{provenance.REDACTED}/src/corpus.parquet", cleaned)
        self.assertIn(f"/home/{provenance.REDACTED}/data/run.json", cleaned)
        self.assertIn(f"C:\\Users\\{provenance.REDACTED}\\data\\run.json", cleaned)

    def test_build_provenance_automatically_redacts_nested_runner_params(self) -> None:
        private_ip = ".".join(("192", "168", "10", "4"))
        mac_path = "/" + "/".join(("Users", "tester", "datasets", "rows.parquet"))
        fake_val = "sk-" + "x" * 32

        record = provenance.build_provenance(
            suite="spark_serving",
            model="example-model",
            decoding=provenance.make_decoding_config(),
            endpoint_url=f"http://user:pass@{private_ip}:8000/v1?key=abc",
            runner_params={
                "headers": {"Authorization": f"Bearer {fake_val}", "Content-Type": "application/json"},
                "api_key": fake_val,
                "corpus_path": Path(mac_path),
                "max_tokens": 1024,
                "context_tokens": 24576,
                "doc_url": "https://example.com/v1",
            },
            assay_git_sha=None,
            timestamp_utc="2026-12-17T00:00:00Z",
        )

        serialized = json.dumps(record)
        for leaked in (private_ip, "tester", fake_val, "user:pass", "key=abc"):
            self.assertNotIn(leaked, serialized)
        self.assertEqual(record["endpoint"], f"http://{provenance.REDACTED}:8000/v1")
        self.assertEqual(record["runner_params"]["headers"]["Authorization"], provenance.REDACTED)
        self.assertEqual(record["runner_params"]["headers"]["Content-Type"], "application/json")
        self.assertEqual(record["runner_params"]["api_key"], provenance.REDACTED)
        self.assertEqual(record["runner_params"]["max_tokens"], 1024)
        self.assertEqual(record["runner_params"]["context_tokens"], 24576)
        self.assertEqual(record["runner_params"]["doc_url"], "https://example.com/v1")


if __name__ == "__main__":
    unittest.main()
