"""PII and secret redaction for text that leaves the process.

Applied before trace text reaches an LLM judge, the embeddings API, a drafted
issue, a queue file, an eval case, or an error message. It is regex-based: a
backstop for common shapes, not a substitute for a proper PII inventory. When a
pattern is ambiguous it errs towards redacting, because a leaked credential in
a public tracker costs more than a judge seeing `[REDACTED_SECRET]`.

Trace text is attacker-influenced and can be large, so every pattern must run in
linear time: anchor the start of any unbounded run with a lookbehind so that the
engine can't retry it from each position inside the run.
"""

import re
from collections.abc import Callable
from typing import Any, Final

_SECRET: Final = "[REDACTED_SECRET]"  # noqa: S105 -- the replacement marker, not a secret

# Credentials recognizable on their own, by their issuer's prefix or structure.
_KNOWN_SECRET_RE: Final = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:AKIA|ASIA|AIDA|AROA|ABIA|ACCA)[0-9A-Z]{16}(?![0-9A-Za-z])"  # AWS key ID
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"  # GitHub
    r"|glpat-[\w-]{16,}"  # GitLab
    r"|(?:sk|rk|pk)[-_](?:live|test)[-_][A-Za-z0-9]{10,}"  # Stripe
    r"|sk-[A-Za-z0-9_-]{16,}"  # OpenAI, Anthropic, Langfuse
    r"|lsv2_[a-z]{2}_[A-Za-z0-9_]{16,}"  # LangSmith
    r"|lin_(?:api|oauth)_[A-Za-z0-9]{16,}"  # Linear
    r"|ATATT[\w=-]{20,}"  # Atlassian
    r"|xox[a-z]-[A-Za-z0-9-]{10,}|xapp-[A-Za-z0-9-]{10,}"  # Slack
    r"|AIza[\w-]{30,}|ya29\.[\w-]{20,}"  # Google
    r"|hf_[A-Za-z0-9]{20,}|npm_[A-Za-z0-9]{30,}|pypi-[\w-]{30,}"
    r"|SG\.[\w-]{16,}\.[\w-]{16,}"  # SendGrid
    r"|eyJ[\w-]{8,}\.eyJ[\w-]{8,}(?:\.[\w-]*)?"  # JWT
    r")"
)
# The body also matches literal backslashes: traces often hold JSON-escaped keys.
_PRIVATE_KEY_RE: Final = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
    r"(?:\s*(?:Proc-Type|DEK-Info|Version|Comment):[^\n\\]*)*"
    r"[A-Za-z0-9+/=\s\\]*"
    r"(?:-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----)?"
)
_SLACK_WEBHOOK_RE: Final = re.compile(r"(hooks\.slack\.com/(?:services|workflows)/)[\w/-]+")
_URL_CREDENTIALS_RE: Final = re.compile(r"(://)[^\s/:@\"']{0,256}:[^\s/@\"']{1,256}(?=@)")
_AUTH_HEADER_RE: Final = re.compile(
    r"(\bauthorization[\"']?\s{0,5}[:=]\s{0,5}[\"']?(?:(?:basic|bearer|token)\s+)?"
    r"|\bbearer\s+(?=[^\s\"']{0,256}\d))"
    r"(?!\[REDACTED_)[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)
# `password: hunter2`, `"apiKey": "..."`, `aws_secret_access_key=...`. The key
# name is kept so a reader can tell what was there.
_ASSIGNMENT_RE: Final = re.compile(
    r"((?:(?P<password>passw(?:or)?d|passphrase|passcode)"
    r"|pwd(?=[\"']?\s{0,5}[:=]\s{0,5}[^\s/~.])"  # but not the shell's PWD=/some/dir
    r"|secret|token|credentials?|(?:api|access|account|private|signing|encryption)[_-]?key)"
    r"(?:[_-]?(?:key|value))?"
    r"(?:\\?[\"'])?\s{0,5}(?:=>|:=|[:=])\s{0,5})"
    r"(?:(?P<quote>\\?[\"'])(?!\[REDACTED_)(?(password)[^\"'\\\n]{4,}"
    # Outside passwords, a short value with no digit is likelier a word than a key.
    r"|(?:[^\"'\\\n]{16,}|(?=[^\"'\\\n]{0,15}\d)[^\"'\\\n]{6,}))(?P=quote)"
    r"|(?!\[REDACTED_)(?(password)|(?=[^\s\"',;&}\])]{0,256}\d)(?=[^\s\"',;&}\])]{8}))"
    r"[^\s\"'\\,;&}\])]{4,})",
    re.IGNORECASE,
)
_SPOKEN_PASSWORD_RE: Final = re.compile(
    r"(\b(?:password|passcode|passphrase|pin)\s+is\s+[\"']?)"
    r"(?=[^\s\"',;]{0,256}\d)[^\s\"',;]{4,}",
    re.IGNORECASE,
)

# 13-19 digits, contiguous or in the groups printed on cards.
_CARD_RE: Final = re.compile(
    r"(?<![A-Za-z0-9])(?:[2-6]\d{12,18}"
    r"|[2-6]\d{3}([ -])\d{4}\1\d{4}\1\d{1,7}"
    r"|3\d{3}([ -])\d{6}\2\d{4,5})(?![A-Za-z0-9])"
)

_EMAIL_RE: Final = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+\.[\w.-]+\b")
# US phone shapes: optional +1/1 country prefix, area code either
# parenthesized ("(555) 123-4567") or bare with -, ., or space separators,
# plus the original bare-10-digit form. 9-digit runs intentionally don't match.
_PHONE_RE: Final = re.compile(
    r"(?:\+1[-.\s]?|\b1[-.\s])?"  # optional country code
    r"(?:\(\d{3}\)\s?|\b\d{3}[-.\s]?)"  # area code
    r"\d{3}[-.\s]?\d{4}\b"
)
_SSN_RE: Final = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_ACCOUNT_RE: Final = re.compile(r"\b(?:account|acct)[#:\s]+(\d{6,})\b", re.IGNORECASE)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        value = int(char) * (2 if i % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def _redact_card(match: re.Match[str]) -> str:
    """Card-length numbers in a card issuer's range. The checksum decides only
    where other IDs are likely: 17-19 digits, or the sparse 2-series."""
    digits = re.sub(r"\D", "", match.group(0))
    is_card = (len(digits) <= 16 and digits[0] in "3456") or _luhn_valid(digits)
    return "[REDACTED_CARD]" if is_card else match.group(0)


def _redact_assignment(match: re.Match[str]) -> str:
    quote = match.group("quote") or ""
    return f"{match.group(1)}{quote}{_SECRET}{quote}"


# Order matters: whole credentials before the generic shapes that could match
# part of one, and card numbers before phone numbers.
_PATTERNS: Final[list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]]] = [
    (_PRIVATE_KEY_RE, _SECRET),
    (_KNOWN_SECRET_RE, _SECRET),
    (_SLACK_WEBHOOK_RE, rf"\1{_SECRET}"),
    (_URL_CREDENTIALS_RE, rf"\1{_SECRET}"),
    (_AUTH_HEADER_RE, rf"\1{_SECRET}"),
    (_ASSIGNMENT_RE, _redact_assignment),
    (_SPOKEN_PASSWORD_RE, rf"\1{_SECRET}"),
    (_CARD_RE, _redact_card),
    (_EMAIL_RE, "[REDACTED_EMAIL]"),
    (_SSN_RE, "[REDACTED_SSN]"),
    (_ACCOUNT_RE, "[REDACTED_ACCOUNT]"),
    (_PHONE_RE, "[REDACTED_PHONE]"),
]


def redact(text: str) -> str:
    """Replace PII and credentials in `text` with `[REDACTED_*]` markers."""
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def redact_value(value: Any) -> Any:
    """`redact` every string inside a JSON-like value; the shape is unchanged."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v) for v in value]
    return value
