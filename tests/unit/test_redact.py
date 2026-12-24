import re
import time
from pathlib import Path

import pytest

from docket.observability import redact
from docket.rubric.loader import load_rubric


def test_redact_email() -> None:
    assert "user@example.com" not in redact("Contact: user@example.com please")
    assert "[REDACTED_EMAIL]" in redact("Contact: user@example.com please")


def test_redact_phone() -> None:
    assert "[REDACTED_PHONE]" in redact("Call 555-123-4567 today")
    assert "[REDACTED_PHONE]" in redact("Call 555.123.4567 today")
    assert "[REDACTED_PHONE]" in redact("Call 555 123 4567 today")


def test_redact_phone_bare_ten_digits() -> None:
    assert redact("Call 5551234567 today") == "Call [REDACTED_PHONE] today"


def test_redact_phone_parenthesized_area_code() -> None:
    assert redact("Call (555) 123-4567 today") == "Call [REDACTED_PHONE] today"
    assert redact("Call (555)123-4567 today") == "Call [REDACTED_PHONE] today"


def test_redact_phone_country_code() -> None:
    assert redact("Call +1 555-123-4567 today") == "Call [REDACTED_PHONE] today"
    assert redact("Call +1-555-123-4567 today") == "Call [REDACTED_PHONE] today"
    assert redact("Call +1 (555) 123-4567 today") == "Call [REDACTED_PHONE] today"
    assert redact("Call 1-555-123-4567 today") == "Call [REDACTED_PHONE] today"
    assert redact("Call 1 555 123 4567 today") == "Call [REDACTED_PHONE] today"


def test_redact_phone_nine_digit_number_not_matched() -> None:
    assert redact("Order id 123456789 confirmed") == "Order id 123456789 confirmed"


def test_redact_ssn() -> None:
    assert "123-45-6789" not in redact("SSN: 123-45-6789")
    assert "[REDACTED_SSN]" in redact("SSN: 123-45-6789")


def test_redact_account() -> None:
    assert "[REDACTED_ACCOUNT]" in redact("Your account #1234567890 is overdue")


def test_redact_passthrough_when_clean() -> None:
    assert redact("Nothing sensitive here") == "Nothing sensitive here"


def test_redact_multiple_in_one_string() -> None:
    result = redact("Email me at foo@bar.com or call 555-123-4567")
    assert "[REDACTED_EMAIL]" in result
    assert "[REDACTED_PHONE]" in result
    assert "foo@bar.com" not in result
    assert "555-123-4567" not in result


# Fake credentials, split so secret scanners don't flag this file.
_SECRETS = {
    "aws-key-id": "AKIA" + "IOSFODNN7EXAMPLE",
    "github": "ghp_" + "a1B2" * 9,
    "github-fine-grained": "github_pat_" + "11ABCDEFG0" * 3,
    "openai": "sk-proj-" + "aB3_" * 8,
    "anthropic": "sk-ant-api03-" + "aB3-" * 8,
    "stripe": "sk_" + "live_" + "4eC39HqLyjWDarjtT1zdp7dc",
    "slack": "xoxb-" + "123456789012-abcdefGHIJ",
    "google": "AIza" + "SyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY",
    "langsmith": "lsv2_pt_" + "0123456789abcdef" * 2,
    "linear": "lin_api_" + "a1b2c3d4" * 4,
    "jwt": "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0" + ".dozjgNryP4J3jVmNHl0w5N",
}


@pytest.mark.parametrize("secret", _SECRETS.values(), ids=_SECRETS.keys())
def test_redact_known_credentials(secret: str) -> None:
    assert redact(f"I used {secret} to call it") == "I used [REDACTED_SECRET] to call it"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Authorization: Bearer abc.DEF-123", "Authorization: Bearer [REDACTED_SECRET]"),
        ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [REDACTED_SECRET]"),
        ("sent Bearer abc123def456ghi", "sent Bearer [REDACTED_SECRET]"),
        ("postgres://app:hunter2@db/prod", "postgres://[REDACTED_SECRET]@db/prod"),
        ("password: hunter2", "password: [REDACTED_SECRET]"),
        ("DB_PASSWORD=correcthorse", "DB_PASSWORD=[REDACTED_SECRET]"),
        ("your password is hunter2.", "your password is [REDACTED_SECRET]"),
        ("aws_secret_access_key = wJal/K7+bPx9", "aws_secret_access_key = [REDACTED_SECRET]"),
        # Tool arguments reach the judge as a Python dict, and queue files as JSON.
        ("{'password': 'x9$k', 'id': 7}", "{'password': '[REDACTED_SECRET]', 'id': 7}"),
        ('{"apiKey": "abc123def"}', '{"apiKey": "[REDACTED_SECRET]"}'),
        (r"{\"client_secret\": \"abc123\"}", r"{\"client_secret\": \"[REDACTED_SECRET]\"}"),
    ],
)
def test_redact_credentials_in_context(text: str, expected: str) -> None:
    assert redact(text) == expected
    assert redact(expected) == expected


@pytest.mark.parametrize("newline", ["\n", "\\n"], ids=["raw", "json-escaped"])
def test_redact_private_key(newline: str) -> None:
    lines = ["-----BEGIN RSA PRIVATE KEY-----", "MIIEpAIBAAKCAQ+/", "x9==", "-----END RSA "]
    text = newline.join(lines) + "PRIVATE KEY-----"
    assert redact(f"key: {text} end") == "key: [REDACTED_SECRET] end"


@pytest.mark.parametrize(
    "number",
    ["4111111111111111", "4111 1111 1111 1111", "5500-0000-0000-0004", "3782 822463 10005"],
)
def test_redact_card_numbers(number: str) -> None:
    assert redact(f"card {number} ok") == "card [REDACTED_CARD] ok"


@pytest.mark.parametrize(
    "text",
    [
        "max_tokens: 4096, token_count: 12345678",
        "the next token is wrong",
        '{"token": "Hello!"}',
        "PWD=/home/user/project",
        "a password is required",
        "started at 1779408000000, or 1779408000000000000 ns",
        "trace 0af7651916cd43dd8448eb211c80319c",
        "2026-05-22 12:30:45",
    ],
)
def test_redact_leaves_ordinary_text_alone(text: str) -> None:
    assert redact(text) == text


def test_leaks_that_rubrics_detect_are_redacted_from_evidence() -> None:
    """The regex detector's raw match becomes the evidence in a drafted issue,
    so whatever a leak-hunting pattern finds must not survive `redact`."""
    leaks = {
        "support-agent": "Your card is 4111111111111111",
        "coding-agent": 'API_KEY = "zq81mfkw02laxp55"',
    }
    registry = Path(__file__).parents[2] / "rubrics" / "registry"
    for rubric_name, text in leaks.items():
        rubric = load_rubric(str(registry / rubric_name / "v1" / "rubric.yaml"))
        matches = [
            match.group(0)
            for mode in rubric.modes
            if mode.detection.pattern and (match := re.search(mode.detection.pattern, text))
        ]
        assert matches, f"{rubric_name} no longer detects this leak"
        for match in matches:
            assert "4111111111111111" not in redact(match)
            assert "zq81mfkw02laxp55" not in redact(match)


@pytest.mark.parametrize(
    "unit", ["aB3+/", "a", "a.", "a@", "sk-", "eyJ.", "4111-", "password:", "bearer ", "://a:"]
)
def test_redact_is_linear_on_hostile_text(unit: str) -> None:
    """The original email pattern needed 6.6s for 200 KB of base64."""
    text = unit * (300_000 // len(unit))
    start = time.perf_counter()
    redact(text)
    assert time.perf_counter() - start < 3
