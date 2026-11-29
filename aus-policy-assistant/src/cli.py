"""Ask the AUS policy assistant from the terminal.

    python -m src.cli "can I get kicked out for low GPA?"
    python -m src.cli --level graduate --show-passages "how long can I stay on probation?"
    python -m src.cli            # interactive: follow-up questions use the earlier
                                 # turns; "graduate" or "undergraduate" re-asks
                                 # the last one; "quit" exits
"""

import argparse

import ollama

from src.answer import Answer, answer_question, source_line
from src.retrieve import LEVELS
from src.rewrite import same_text


def print_answer(a: Answer, show_passages: bool = False) -> None:
    print(f"\n{a.text}\n")
    if a.note:
        print(f"Note: {a.note}\n")
    if a.citations:
        print("Sources:")
        for k, p in enumerate(a.citations, start=1):
            print(f"  {source_line(k, p)}\n      {p.link}")
    if show_passages:
        print(f"\nRetrieved passages ({a.level}):")
        for n, p in enumerate(a.passages, start=1):
            print(f"  [{n}] {p.score:.3f}  {p.id}\n      {p.text[:160]}...")
    reason = f", refused: {a.refusal_reason}" if a.refused else ""
    print(f"\n({a.seconds:.1f}s, level: {a.level}{reason})")


def ask(question: str, level, show_passages: bool, history=None):
    """Answer and print; returns the Answer (None on an Ollama error)."""
    try:
        a = answer_question(question, level, history)
    except ConnectionError:
        print("Can't reach Ollama. Start it (open the Ollama app or run `ollama serve`).")
        return None
    except ollama.ResponseError as e:
        print(f"Ollama error: {e}")
        return None
    if not same_text(a.search_question, question):
        print(f"(searched for: {a.search_question})")
    print_answer(a, show_passages)
    return a


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask about AUS policies.")
    parser.add_argument("question", nargs="*", help="the question (omit for interactive mode)")
    parser.add_argument("--level", choices=LEVELS, help="student level (default: detected, else undergraduate)")
    parser.add_argument("--show-passages", action="store_true", help="also print the retrieved passages and scores")
    args = parser.parse_args()

    if args.question:
        ask(" ".join(args.question), args.level, args.show_passages)
        return

    print('Ask about AUS policies. Type "graduate" or "undergraduate" to re-ask the last question for that level, "quit" to exit.')
    history = []    # earlier answers: follow-ups are rewritten using them
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("quit", "exit"):
            break
        if line.lower() in LEVELS:
            if history:     # re-ask the last (standalone) question for that level
                a = ask(history[-1].search_question or history[-1].question, line.lower(), args.show_passages)
                history += [a] if a else []
            else:
                print("Ask a question first.")
        elif line:
            a = ask(line, args.level, args.show_passages, history)
            history += [a] if a else []


if __name__ == "__main__":
    main()
