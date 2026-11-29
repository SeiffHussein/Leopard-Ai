import pytest

from src.guardrails import EMAIL_PLACEHOLDER, PHONE_PLACEHOLDER, redact_pii


def test_redacts_emails():
    out = redact_pii("Contact j.doe@example.edu or JaneDoe+x@sub.example.ae.")
    assert out == f"Contact {EMAIL_PLACEHOLDER} or {EMAIL_PLACEHOLDER}."


def test_allowed_email_is_kept_case_insensitive():
    out = redact_pii("Email Registrar@Example.edu", allowed_emails={"registrar@example.edu"})
    assert out == "Email Registrar@Example.edu"


@pytest.mark.parametrize("phone", [
    "+971 6 555 0123",
    "+971-6-555-0123",
    "+97165550123",
    "06 555 0123",
    "(06) 555-0123",
    "050 123 4567",
    "0501234567",
    "00971 6 555 0123",
    "971 6 555 0123",
    "Tel. 555 0123",
    "Phone: 555-0123",
    "ext. 2345",
])
def test_redacts_phone_formats(phone):
    assert redact_pii(f"Call {phone} today") == f"Call {PHONE_PLACEHOLDER} today"


@pytest.mark.parametrize("text", [
    "The 2025-26 catalog",
    "Deadline: 01-09-2025",
    "A GPA of 2.00 for 120 credit hours",
    "COE 424 and MTH 103",
    "Room 0123",
    "Student ID b00012345",
    "Grade points 0.00 0.67 1.00 1.33 1.67 2.00",
    "Rooms 0123 0124 0125",
    "Exam week 01.09.2025-05.09.2025",
    "ISBN 0-13-110362-8",
    "Section 4.2.1 of the catalog",
])
def test_leaves_non_phone_numbers_alone(text):
    assert redact_pii(text) == text


def test_allowed_phone_matches_on_digits():
    out = redact_pii("Call +971-6-555-0100", allowed_phones={"+971 6 555 0100"})
    assert out == "Call +971-6-555-0100"


def test_two_phones_in_a_row_are_both_redacted():
    out = redact_pii("06 555 0123, 06 555 0456")
    assert out == f"{PHONE_PLACEHOLDER}, {PHONE_PLACEHOLDER}"


def test_number_and_extension_are_both_redacted():
    out = redact_pii("Call +971 6 555 0123 ext. 2345.")
    assert out == f"Call {PHONE_PLACEHOLDER} {PHONE_PLACEHOLDER}."
