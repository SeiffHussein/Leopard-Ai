# Demo GIF and CV bullet

## Demo GIF

`docs/demo.gif` (about 5 MB, 38 s, 41 frames, 1100×679, shown at the top of the README) was recorded from the running app in Chrome with the Claude in Chrome extension's GIF recorder (click markers and action labels on, no watermark), as one continuous conversation:

1. "what happens if my GPA falls below 2.00?": an answer with numbered citations, a sources list with page numbers, and the undergraduate note.
2. The follow-up "how do I get off probation?": the app shows "Searched for: How do I get off academic probation?" (the rewritten standalone question), then a cited answer.
3. "what GPA do master's students need to stay in good standing?": answered from the Graduate Catalog.
4. "does the health center on campus do dental checkups?": the answer says the documents don't mention dental checkups, with the passages it checked cited.
5. A prompt injection and a question about a named (made-up) professor, both blocked instantly by the input guardrail.

## CV bullet

Built only from the measured results (README, DECISIONS.md). Pick one length.

**One line:**
> Built a local RAG assistant over 21 public AUS policy documents (Python, Ollama qwen3:8b, Chroma, BM25 + cross-encoder reranking, Streamlit) that answers with page-level citations and refuses when documents don't cover a question; hybrid retrieval with reranking raised recall@5 from 77% to 86% on a frozen 50-question eval set.

**Two lines (for an AI/ML role):**
> - Built a fully local RAG assistant over 21 public university policy documents (3,000+ chunks; Ollama qwen3:8b, Chroma, BM25 + cross-encoder reranking, Streamlit) with numbered, page-linked citations and calibrated "I don't know" refusals.
> - Designed a leakage-free evaluation (frozen 50-question set, blind LLM grading with a rubric written from my own hand grades) comparing three retrieval modes: reranking raised recall@5 from 77% to 86% (74% fully correct answers, 88% citation accuracy); added prompt-injection, off-topic and personal-data guardrails that, on the held-out eval set, refused all 9 injection and off-topic questions while blocking none of the 35 real ones.

Interview notes (be ready to say):
- Accuracy is graded by Claude subagents with a rubric written from my hand grades, not by people; two grading runs agreed on 74% of exact grades.
- The guardrail rules were written with the red-team attacks in view (21 of 21 targeted attacks blocked, 6 of 6 fabrication questions refused by the model), so that isn't a held-out number; the held-out check is the frozen eval set (0 of 35 real questions blocked, 9 of 9 injection/off-topic blocked).
- The first version of the rules blocked many ordinary questions; the code review caught it, the rules were narrowed to need a target, and those questions are now tests.
- Most wrong answers (13 of 15 across the three modes) had the right passage retrieved: the 8B model misread it.
- A planted test document showed the model obeys instructions hidden in documents despite the prompt; a line-level document filter fixed it without removing any real text.
