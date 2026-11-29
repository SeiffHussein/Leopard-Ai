"""Guardrails. Milestone 1 only needs PII redaction; input checks come in milestone 5."""

import re

# Something@domain.tld
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Phone numbers, as four explicit patterns (spaces or dashes between groups;
# dots are not separators, so decimals like "0.67 1.00" and dates like
# "01.09.2025" never match):
#   international with "+":   +971 6 515 1234, +971-50-123-4567, +97165151234
#   UAE without "+":          00971 6 515 1234, 971 6 515 1234
#   UAE local:                06 515 1234, (06) 515-1234, 050 123 4567, 0501234567
#   after a label:            Tel. 515 2345, Phone: 515-2345, ext. 2345
_NOT_AFTER = r"(?<![\w.+])"
_NOT_BEFORE = r"(?!\d)(?!\.\d)"
PHONE_RE = re.compile(
    _NOT_AFTER + r"(?:"
    r"\+\d{1,3}(?:[ -]?\(?\d{1,4}\)?){2,5}"
    r"|(?:00)?971[ -]?\d{1,2}[ -]?\d{3}[ -]?\d{4}"
    r"|\(?0\d{1,2}\)?[ -]?\d{3}[ -]?\d{4}"
    r"|(?i:\b(?:tel|phone|mobile|fax|ext|extension)\b\.?:?[ ]*)\d{3,4}(?:[ -]\d{3,4})?"
    r")" + _NOT_BEFORE
)

EMAIL_PLACEHOLDER = "[EMAIL REDACTED]"
PHONE_PLACEHOLDER = "[PHONE REDACTED]"


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def redact_pii(text: str, allowed_emails=(), allowed_phones=()) -> str:
    """Replace emails and phone numbers with placeholders.

    Central office contacts can be kept by listing them in `allowed_emails`
    (compared case-insensitively) or `allowed_phones` (compared by digits only,
    so "+971 6 515 1234" and "+971-6-515-1234" are the same number).
    """
    allowed_emails = {e.lower() for e in allowed_emails}
    allowed_phones = {_digits(p) for p in allowed_phones}

    def replace_email(m: re.Match) -> str:
        return m.group() if m.group().lower() in allowed_emails else EMAIL_PLACEHOLDER

    def replace_phone(m: re.Match) -> str:
        return m.group() if _digits(m.group()) in allowed_phones else PHONE_PLACEHOLDER

    text = EMAIL_RE.sub(replace_email, text)
    return PHONE_RE.sub(replace_phone, text)
