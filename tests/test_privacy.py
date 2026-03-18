"""Tests for meeting_copilot.privacy."""
import unittest

from meeting_copilot.privacy import has_pii, redact


class TestRedact(unittest.TestCase):
    def test_email_redacted(self):
        text, types = redact("Contact alice@example.com for details.")
        self.assertIn("[REDACTED:EMAIL]", text)
        self.assertIn("EMAIL", types)
        self.assertNotIn("alice@example.com", text)

    def test_phone_redacted(self):
        text, types = redact("Call me at 555-867-5309.")
        self.assertIn("[REDACTED:PHONE]", text)
        self.assertIn("PHONE", types)

    def test_ssn_redacted(self):
        text, types = redact("My SSN is 123-45-6789.")
        self.assertIn("[REDACTED:SSN]", text)
        self.assertIn("SSN", types)

    def test_credit_card_redacted(self):
        text, types = redact("Card number: 4111 1111 1111 1111.")
        self.assertIn("[REDACTED:CREDIT_CARD]", text)
        self.assertIn("CREDIT_CARD", types)

    def test_multiple_pii_in_one_string(self):
        text, types = redact("Email alice@example.com and SSN 987-65-4321.")
        self.assertIn("EMAIL", types)
        self.assertIn("SSN", types)
        self.assertIn("[REDACTED:EMAIL]", text)
        self.assertIn("[REDACTED:SSN]", text)

    def test_clean_text_unchanged(self):
        text, types = redact("No sensitive info here.")
        self.assertEqual(text, "No sensitive info here.")
        self.assertEqual(types, [])

    def test_redact_returns_types_found_list(self):
        _, types = redact("alice@example.com")
        self.assertIsInstance(types, list)
        self.assertEqual(types, ["EMAIL"])


class TestHasPii(unittest.TestCase):
    def test_email_detected(self):
        self.assertTrue(has_pii("contact me at test@test.org"))

    def test_clean_returns_false(self):
        self.assertFalse(has_pii("The budget is approved."))


class TestRedactionIntegration(unittest.TestCase):
    def test_redaction_disabled_by_default(self):
        import os
        import sys
        # Ensure env var is absent, then reload config to get clean default.
        os.environ.pop("PII_REDACTION", None)
        for mod in list(sys.modules.keys()):
            if "meeting_copilot.config" in mod:
                del sys.modules[mod]
        import meeting_copilot.config as cfg
        self.assertFalse(cfg.PII_REDACTION)

    def test_redact_scrubs_utterance_text(self):
        text = "My email is bob@corp.com and phone is 800-555-1234."
        cleaned, types = redact(text)
        self.assertNotIn("bob@corp.com", cleaned)
        self.assertNotIn("800-555-1234", cleaned)
        self.assertIn("EMAIL", types)
        self.assertIn("PHONE", types)


if __name__ == "__main__":
    unittest.main()
