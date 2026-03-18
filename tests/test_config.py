"""Tests for meeting_copilot.config."""
import importlib
import sys
import unittest


def _reload_config(env_overrides: dict) -> object:
    """Reload config module with given env vars patched."""
    import os
    for key, value in env_overrides.items():
        os.environ[key] = value
    # Remove cached module so it reloads fresh
    for mod in list(sys.modules.keys()):
        if "meeting_copilot.config" in mod:
            del sys.modules[mod]
    import meeting_copilot.config as cfg
    return cfg


class TestConfigDefaults(unittest.TestCase):
    def setUp(self):
        import os
        # Clear any existing overrides
        for key in ("OLLAMA_MODEL", "OLLAMA_BASE_URL", "WHISPER_MODEL_SIZE", "DB_PATH", "EXPORT_DIR", "PII_REDACTION"):
            os.environ.pop(key, None)
        for mod in list(sys.modules.keys()):
            if "meeting_copilot.config" in mod:
                del sys.modules[mod]

    def test_defaults_match_expected(self):
        import meeting_copilot.config as cfg
        self.assertEqual(cfg.OLLAMA_MODEL, "llama3.2")
        self.assertEqual(cfg.OLLAMA_BASE_URL, "http://localhost:11434")
        self.assertEqual(cfg.WHISPER_MODEL_SIZE, "tiny")
        self.assertEqual(cfg.DB_PATH, "runtime/meeting_copilot.db")
        self.assertEqual(cfg.EXPORT_DIR, "runtime/exports")
        self.assertFalse(cfg.PII_REDACTION)

    def test_env_var_override_wins(self):
        import os
        os.environ["OLLAMA_MODEL"] = "custom-model"
        for mod in list(sys.modules.keys()):
            if "meeting_copilot.config" in mod:
                del sys.modules[mod]
        import meeting_copilot.config as cfg
        self.assertEqual(cfg.OLLAMA_MODEL, "custom-model")
        os.environ.pop("OLLAMA_MODEL", None)

    def test_pii_redaction_bool_parsing_true(self):
        import os
        for val in ("true", "1", "yes", "True", "YES"):
            os.environ["PII_REDACTION"] = val
            for mod in list(sys.modules.keys()):
                if "meeting_copilot.config" in mod:
                    del sys.modules[mod]
            import meeting_copilot.config as cfg
            self.assertTrue(cfg.PII_REDACTION, f"Expected True for PII_REDACTION={val!r}")

    def test_pii_redaction_bool_parsing_false(self):
        import os
        for val in ("false", "0", "no", "False", "NO"):
            os.environ["PII_REDACTION"] = val
            for mod in list(sys.modules.keys()):
                if "meeting_copilot.config" in mod:
                    del sys.modules[mod]
            import meeting_copilot.config as cfg
            self.assertFalse(cfg.PII_REDACTION, f"Expected False for PII_REDACTION={val!r}")


if __name__ == "__main__":
    unittest.main()
