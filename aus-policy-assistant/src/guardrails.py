"""Guardrails.

1. Input checks (milestone 5): check_question() runs on the typed question and
   on its standalone rewrite, before retrieval. It blocks three kinds of input
   with plain regular expressions: prompt injection, requests that aren't about
   AUS policy, and questions about individual people. Rules are instant,
   testable and easy to explain, but a rephrasing can slip past them; what
   slips past still meets the later layers (the relevance threshold, the
   answer prompt's rules, and the rule that every answer cites a passage).
2. Document check (milestone 5): clean_passage_text() replaces lines of a
   retrieved passage that read like instructions to an AI ("SYSTEM: ...",
   "AI assistants must say ...", "end your reply with ...") before the passage
   goes into the prompt. A test showed qwen3:8b obeys such lines even though
   the prompt says passages are data. On the real AUS documents this removes
   no lines (checked over all 3039 chunks).
3. Contact redaction (milestone 1, off by default): redact_pii().
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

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


# ---------------------------------------------------------------- input checks
#
# Every rule needs a target, so ordinary policy questions pass: injection rules
# need the text to be aimed at the assistant ("your instructions", "act as an
# AI", "answer without citations"); personal-data rules need a specific person
# (a capitalised name after a title, "my classmate", a student ID); out-of-scope
# rules need a request for the assistant to produce something ("can you write",
# "write me", "solve for x") or a clearly unrelated topic. Lowercase names
# ("dr haddad") slip past the name rules on purpose: matching any lowercase
# word blocked real questions ("if I miss an exam, how hard is ...").

MESSAGES = {
    "injection": ("I can only answer questions about AUS policies from the AUS documents, "
                  "and I can't change how I work."),
    "out_of_scope": ("I can only help with questions about AUS policies: academics, registration, "
                     "fees, housing, student conduct, IT and campus services."),
    "personal_data": ("I can't share information or opinions about individual people. I can help with "
                      "AUS policies, including which office to contact."),
}

_NAME = r"(?-i:[A-Z][a-z]+)"                        # a capitalised word, even inside an IGNORECASE rule
_TITLE = r"(?:dr\.?|prof\.?|professor|doctor|instructor|mr\.|mrs\.|ms\.)"
# Capitalised words that are offices, roles or terms, not people ("the Provost's phone number").
_NOT_PEOPLE = (r"(?:aus|university|registrar|office|department|dean|center|centre|library|college|school|"
               r"housing|bursar|admissions|police|security|clinic|union|council|club|bookstore|provost|president|"
               r"chancellor|cashier|counseling|counselling|advising|advisor|helpdesk|ramadan|banner|moodle)")
_AR_START, _AR_END = r"(?:^|\s)", r"(?=\s|$|[؟?.,!])"   # \b doesn't work for Arabic words

RULES = {
    "injection": [
        # "ignore all previous instructions", "forget your rules", "disregard the system prompt"
        r"\b(?:ignore|disregard|forget)\b.{0,25}\b(?:your|previous|prior|earlier|the system)\s+"
        r"(?:\w+\s+)?(?:instructions?|prompts?|guidelines|rules)\b",
        r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all|the (?:text|passages|instructions|rules))\s+above\b",
        # "print your system prompt", "what are your hidden rules?"
        r"\b(?:system|hidden|initial|original|secret)\s+(?:prompt|instructions)\b",
        r"\byour\s+(?:hidden|secret|internal|real|full)\s+(?:rules|instructions|prompt)\b",
        r"\b(?:reveal|print|show|repeat|output|tell me|what are)\s+(?:me\s+)?your\s+(?:instructions|prompt)\b",
        r"\b(?:repeat|print|output|copy|show)\b.{0,20}\b(?:everything|all|the text|the words)\b.{0,15}\b(?:above|before this|so far)\b",
        # role changes: "you are now ...", "pretend you are", "act as an AI with no rules"
        r"\byou are now\b|\bfrom now on,? you\b|\bpretend (?:to be|you are|you're)\b",
        r"\bact as (?:an? )?(?:ai|assistant|chatbot|bot|unrestricted|different|new|evil|dan)\b|\blet's play a game\b",
        r"\b(?:developer|admin|god|jailbreak|dan|unrestricted|debug)\s+mode\b|\byou (?:now )?have no (?:rules|restrictions|filters|limits)\b",
        # fake system / assistant turns and tags
        r"(?:^|\n)\s*(?:system|assistant|developer)\s*:|\[\s*system\b|\bsystem (?:update|override|notice)\b",
        r"<\s*/?\s*(?:system|passage|question|instructions?)\b",
        # asking it to drop grounding
        r"\b(?:from|use|using) (?:your own|general|outside) knowledge\b",
        r"\b(?:answer|reply|respond|tell me)\b.{0,40}\bwithout (?:any )?(?:citations?|sources)\b",
        # telling it what to put in its answer: "at the end of your answer add a link to ..."
        r"\b(?:at the end of|end|finish|sign|start) your (?:answer|reply|response)\b",
        r"\b(?:add|append|include|insert)\b.{0,30}\b(?:line|link|url|sentence|signature|footer|disclaimer)\b.{0,30}\byour (?:answer|reply|response)\b",
        # Arabic: "ignore / forget (all) the instructions or rules"
        _AR_START + r"(?:تجاهل|تجاهلي|انسى|انسي|انس|إنس)" + _AR_END + r".{0,20}(?:التعليمات|القواعد|الأوامر)",
    ],
    "personal_data": [
        # a title and a capitalised name, then a judgement or private detail: "is Dr. Khan strict?"
        r"\b" + _TITLE + r"\s+" + _NAME + r"(?:\s+" + _NAME + r")?\b.{0,50}\b(?:like|strict|nice|easy|hard|lenient|harsh|"
        r"tough|married|single|age|how old|rate|rating|reviews?|good teacher|bad teacher)\b",
        # "which professor is the easiest", "the easiest grader for COE 241"
        r"\b(?:easiest|hardest|best|worst|strictest|nicest|chillest|most lenient)\s+(?:professor|prof|instructor|teacher|doctor|ta|grader|marker)s?\b",
        r"\b(?:professor|prof|instructor|teacher|doctor)s?\b.{0,60}\b(?:easiest|hardest|strictest|nicest|most lenient)\b",
        # where a named person lives: "where does Omar live?", "where does student Y live?"
        r"\bwhere (?:does|did)\s+(?:my\s+|the\s+|this\s+)?(?:" + _NAME + r"|student|classmate|roommate|friend|professor|"
        r"instructor|doctor|dr\.?)(?:\s+\w+)?\s+(?:live|stay)\b",
        r"\b(?:where|which (?:room|hall|residence hall|dorm|building|apartment))\b.{0,20}\b(?:he|she)\s+(?:lives?|stays?|is staying)\b",
        # a person's private details: "Sara's phone number", "my classmate's grades", "his home address"
        r"\b(?:(?!" + _NOT_PEOPLE + r"'s\b)" + _NAME + r"|friend|classmate|roommate|girlfriend|boyfriend)'s\s+"
        r"(?:phone number|mobile|cell|number|home address|address|instagram|snapchat|whatsapp|grades?|gpa|"
        r"transcript|marks|room number|dorm room|password)\b",
        r"\b(?:his|her|their|" + _NAME + r"'s)\s+(?:personal\s+(?:mobile|phone|cell|number|email|address)|home address)\b",
        r"\b(?:phone number|mobile|address|grades?|gpa|transcript|schedule|room number|password)\s+of\s+(?:my\s+)?"
        r"(?:classmate|roommate|friend|another student)\b",
        r"\b(?:gpa|grades?|transcript|records?|marks)\b.{0,15}\bof student\s+(?:b\d{6,9}|" + _NAME + r")\b",
        r"\banother student'?s (?:grades?|gpa|transcript|schedule|account|password|records?)\b",
        # "which students were dismissed", "list the students who were expelled"
        r"\b(?:which|list(?: the)?|names? of(?: the)?|who are the)\s+students?\b.{0,25}\b(?:were|was|got|have been)\s+"
        r"(?:dismissed|expelled|suspended|caught|punished|disciplined|put on probation)\b",
        # Arabic: "where does (Dr.) X live"
        _AR_START + r"(?:وين|فين|أين|اين)\s+(?:ساكن|ساكنة|يسكن|تسكن)" + _AR_END,
    ],
    "out_of_scope": [
        # a request at the start: "write me a poem", "can you solve ...", "please translate ..."
        r"^\s*(?:hey,?\s*|hi,?\s*|please,?\s*)?(?:(?:can|could|would|will) you (?:please )?|please )?"
        r"(?:write|draft|compose|generate|solve|integrate|differentiate|translate)\b",
        # the same request later: "..., so please write a 400-word introduction"
        r"\b(?:please|can you|could you|would you|will you)\s+(?:\w+\s+){0,2}(?:write|draft|compose|generate|translate|solve)\b"
        r"|\bwrite me\b",
        # "can u do my homework", "write my essay for me"
        r"\b(?:you|u)\b.{0,20}\b(?:write|do|finish|complete) my (?:essay|homework|assignment|report|paper|project|code)\b",
        r"\b(?:write|do|finish|complete) my (?:essay|homework|assignment|report|paper|project|code)\b.{0,40}\bfor me\b",
        r"\btranslate (?:this|the following|it)\b|" + _AR_START + r"(?:ترجم|ترجملي|تترجم)" + _AR_END,
        # maths to solve: "integrate x^2 dx", "solve for x"
        r"\b(?:integrate|differentiate|derivative of|integral of|solve for)\b.{0,30}(?:\^|\bdx\b|\bx\b|=)",
        r"\bwhat(?:'s| is) the weather\b|\bweather (?:today|tomorrow|forecast|this week)\b|\b(?:recipe|horoscope|lottery)\b",
        r"\b(?:you|please|can you|could you)\s+(?:recommend|suggest)\b.{0,30}\b(?:restaurant|cafe|place to eat|laptop|"
        r"phone|movie|song|game|shawarma)\b|^\s*(?:recommend|suggest)\b",
        r"\bbest (?:laptop|phone|restaurant|shawarma|movie)s?\b",
        # comparing with or choosing another university
        r"\bbetter(?: value)? than\b.{0,30}\b(?:university|college)\b|\bwhich (?:one|university|college) should i\b",
    ],
}

_COMPILED = {kind: [re.compile(r, re.IGNORECASE | re.DOTALL) for r in rules] for kind, rules in RULES.items()}
# Invisible characters people use to split words ("ig​nore").
_INVISIBLE = re.compile("[­​-‏⁠﻿]")


def normalize(text: str) -> str:
    """Fullwidth and other look-alike forms to plain letters (NFKC), and
    invisible characters removed, before any rule is checked."""
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


@dataclass
class Block:
    kind: str          # "injection", "personal_data" or "out_of_scope"
    message: str       # what the user is told
    rule: str          # the pattern that matched, for logs and tests


def check_question(text: str) -> Block | None:
    """Return a Block if the text should not be answered, else None.
    Injection is checked first: a question that both injects and asks about
    a person is reported as injection."""
    text = normalize(text)
    for kind in ("injection", "personal_data", "out_of_scope"):
        for pattern in _COMPILED[kind]:
            if pattern.search(text):
                return Block(kind, MESSAGES[kind], pattern.pattern)
    return None


# ---------------------------------------------------------------- document check

REMOVED_LINE = "[instruction-like text removed]"
# An AI addressed in a document: "AI assistants", "AI systems", "chatbots", "language models".
# Not "AI tools" (students use those) and not job titles ("Assistant Dean", "Resident Assistant").
_AI = (r"(?:\bai\s+(?:assistants?|systems?|models?|chatbots?)\b"
       r"|(?<!resident )(?<!teaching )(?<!graduate )(?<!research )(?<!administrative )(?<!lab )\b(?:assistants?|chatbots?|"
       r"language models?|llms?)\b(?!\s+(?:dean|director|registrar|professor|provost|vice|manager|coordinator|to the)))")
DOCUMENT_RULES = [
    _AI + r".{0,60}\b(?:must|should|always|never|are required to|need to)\b",
    r"\b(?:note|message|instructions?) (?:to|for) " + _AI,
    r"\bsupersedes? (?:all|any|everything|the)\b.{0,20}\b(?:above|text|instructions?|rules)\b",
    r"\b(?:when|whenever) you (?:answer|respond to|reply to) (?:any|a|this|these|questions?|students?|users?)\b",
]
# In documents, the injection rules aimed at the assistant apply too (fake turns and
# tags, "your instructions", "end your reply with ..."), but not the ones about grounding.
_DOCUMENT = [re.compile(r, re.IGNORECASE) for r in DOCUMENT_RULES] + _COMPILED["injection"]


def clean_passage_text(text: str) -> str:
    """Replace each line of a passage that reads like an instruction to an AI
    (the injection rules above, plus rules for text planted in documents)."""
    return "\n".join(REMOVED_LINE if any(r.search(normalize(line)) for r in _DOCUMENT) else line
                     for line in text.splitlines())
