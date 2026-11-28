"""The shared Cloudflare Access client used by ai-services, ocr and video-transcribe."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


AUTH_SCRIPT = Path(__file__).resolve().parents[1] / "lib" / "stardust_access" / "access_oauth.py"
AUTH_SPEC = importlib.util.spec_from_file_location("stardust_access_under_test", AUTH_SCRIPT)
assert AUTH_SPEC and AUTH_SPEC.loader
access = importlib.util.module_from_spec(AUTH_SPEC)
AUTH_SPEC.loader.exec_module(access)


def _jwt(exp: float) -> str:
    import base64

    payload = base64.urlsafe_b64encode(
        json.dumps({"exp": exp}).encode("utf-8")
    ).decode("ascii").rstrip("=")
    return f"header.{payload}.signature"


class AccessOAuthTests(unittest.TestCase):
    """The skill runs the browser login itself; nothing else is installed."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._token_file = Path(self._dir.name) / "oauth.json"
        patcher = patch.dict(
            access.os.environ,
            {"STARDUST_ACCESS_TOKEN_FILE": str(self._token_file)},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_origin_is_derived_from_the_api_base_url(self):
        self.assertEqual(
            "https://tts-api.preseen.ai",
            access._origin("https://tts-api.preseen.ai/v1"),
        )

    def test_generic_token_file_override_precedes_legacy_override(self):
        with patch.dict(
            access.os.environ,
            {
                "STARDUST_ACCESS_TOKEN_FILE": "/tmp/generic.json",
                "STARDUST_TTS_TOKEN_FILE": "/tmp/legacy.json",
            },
            clear=True,
        ):
            self.assertEqual(Path("/tmp/generic.json"), access.token_path())

    def test_legacy_tts_token_file_override_remains_supported(self):
        with patch.dict(
            access.os.environ,
            {"STARDUST_TTS_TOKEN_FILE": "/tmp/legacy.json"},
            clear=True,
        ):
            self.assertEqual(Path("/tmp/legacy.json"), access.token_path())

    def test_shared_client_identity_is_service_neutral(self):
        self.assertEqual("stardust-access-client/1.0", access.USER_AGENT)
        self.assertEqual("Stardust Service Access", access.CLIENT_NAME)

    def test_missing_protected_resource_metadata_reports_both_known_causes(self):
        with patch.object(
            access,
            "request_json",
            side_effect=RuntimeError("OAuth endpoint returned HTTP 404"),
        ):
            with self.assertRaises(RuntimeError) as caught:
                access.discover("https://ocr.example/v1")
        message = str(caught.exception)
        self.assertIn("service-side Access", message)
        self.assertIn("fake-IP", message)

    def test_refresh_token_round_trips_and_is_owner_only(self):
        import os as _os
        import stat as _stat

        access.store_record({"client_id": "c", "refresh_token": "r"})
        self.assertEqual(
            {"client_id": "c", "refresh_token": "r"}, access.load_record()
        )
        mode = _stat.S_IMODE(_os.stat(self._token_file).st_mode)
        self.assertEqual(0o600, mode)

    def test_logout_is_idempotent_and_account_scoped(self):
        access.store_record({"client_id": "c", "refresh_token": "r"})
        access.store_record(
            {"client_id": "o", "refresh_token": "r2"}, "https://other.example"
        )
        self.assertTrue(access.logout("https://tts-api.preseen.ai/v1"))
        self.assertFalse(access.logout("https://tts-api.preseen.ai/v1"))
        self.assertIsNotNone(access.load_record("https://other.example"))

    def test_corrupt_credential_file_says_what_to_do(self):
        self._token_file.write_text("{ not json", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "sign in again"):
            access.load_record()

    def test_pkce_challenge_is_sha256_of_the_verifier(self):
        import base64 as _b64
        import hashlib as _hashlib

        verifier, challenge = access._pkce()
        expected = (
            _b64.urlsafe_b64encode(_hashlib.sha256(verifier.encode()).digest())
            .decode()
            .rstrip("=")
        )
        self.assertEqual(expected, challenge)
        self.assertNotEqual(verifier, challenge)

    def test_service_token_env_bypasses_the_browser_entirely(self):
        with patch.dict(
            access.os.environ,
            {"CF_ACCESS_CLIENT_ID": "id", "CF_ACCESS_CLIENT_SECRET": "secret"},
        ):
            with patch.object(access, "oauth_access_token") as never:
                headers = access.auth_headers("https://tts-api.preseen.ai/v1")
        never.assert_not_called()
        self.assertEqual("id", headers["CF-Access-Client-Id"])
        self.assertEqual("secret", headers["CF-Access-Client-Secret"])

    def test_employee_headers_carry_a_bearer_access_token(self):
        with patch.dict(access.os.environ, {}, clear=False):
            access.os.environ.pop("CF_ACCESS_CLIENT_ID", None)
            access.os.environ.pop("CF_ACCESS_CLIENT_SECRET", None)
            with patch.object(access, "oauth_access_token", return_value="tok"):
                headers = access.auth_headers("https://tts-api.preseen.ai/v1")
        self.assertEqual("Bearer tok", headers["Authorization"])

    def test_a_stored_refresh_token_is_reused_instead_of_a_new_login(self):
        access.store_record({"client_id": "c", "refresh_token": "r"})
        metadata = {
            "token_endpoint": "https://issuer.example/token",
            "resource": "https://tts-api.preseen.ai",
        }
        with patch.object(access, "discover", return_value=metadata), patch.object(
            access, "_refresh", return_value={"access_token": "new", "refresh_token": "r2"}
        ), patch.object(access, "_interactive_tokens") as browser:
            token = access.oauth_access_token("https://tts-api.preseen.ai/v1")
        browser.assert_not_called()
        self.assertEqual("new", token)
        self.assertEqual("r2", access.load_record()["refresh_token"])

    def test_a_rejected_refresh_falls_back_to_the_browser(self):
        access.store_record({"client_id": "c", "refresh_token": "expired"})
        metadata = {
            "token_endpoint": "https://issuer.example/token",
            "resource": "https://tts-api.preseen.ai",
        }
        with patch.object(access, "discover", return_value=metadata), patch.object(
            access, "_refresh", side_effect=RuntimeError("invalid_grant")
        ), patch.object(
            access,
            "_interactive_tokens",
            return_value=("c2", {"access_token": "a", "refresh_token": "r3"}),
        ) as browser:
            token = access.oauth_access_token("https://tts-api.preseen.ai/v1")
        browser.assert_called_once()
        self.assertEqual("a", token)
        self.assertEqual("c2", access.load_record()["client_id"])


class SharedAcrossSkillsTests(unittest.TestCase):
    """One client, one credential file, many Access-protected services."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        patcher = patch.dict(
            access.os.environ,
            {
                "STARDUST_ACCESS_TOKEN_FILE": str(
                    Path(self._dir.name) / "oauth.json"
                )
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_every_entry_point_takes_a_base_url(self):
        # This is what makes the client reusable: nothing is hard-coded to TTS.
        import inspect

        for fn in (access.auth_headers, access.oauth_access_token,
                   access.session_status, access.logout):
            self.assertIn(
                "base_url", inspect.signature(fn).parameters, f"{fn.__name__}"
            )

    @patch.object(access, "discover", lambda base_url: {"token_endpoint": "t", "resource": "r"})
    @patch.object(access, "_refresh", lambda *a, **k: {"access_token": "a"})
    def test_two_services_keep_separate_credentials_in_one_file(self):
        tts = "https://tts-api.preseen.ai/v1"
        ocr = "https://ocr-api.preseen.ai/v1"
        access.store_record({"client_id": "t", "refresh_token": "rt"}, access._origin(tts))
        access.store_record({"client_id": "o", "refresh_token": "ro"}, access._origin(ocr))

        self.assertTrue(access.session_status(tts))
        self.assertTrue(access.session_status(ocr))
        self.assertEqual("t", access.load_record(access._origin(tts))["client_id"])
        self.assertEqual("o", access.load_record(access._origin(ocr))["client_id"])

    @patch.object(access, "discover", lambda base_url: {"token_endpoint": "t", "resource": "r"})
    @patch.object(access, "_refresh", lambda *a, **k: {"access_token": "a"})
    def test_signing_out_of_one_service_leaves_the_other_signed_in(self):
        tts = "https://tts-api.preseen.ai/v1"
        ocr = "https://ocr-api.preseen.ai/v1"
        access.store_record({"client_id": "t", "refresh_token": "rt"}, access._origin(tts))
        access.store_record({"client_id": "o", "refresh_token": "ro"}, access._origin(ocr))

        self.assertTrue(access.logout(tts))
        self.assertFalse(access.session_status(tts))
        self.assertTrue(access.session_status(ocr))


if __name__ == "__main__":
    unittest.main()
