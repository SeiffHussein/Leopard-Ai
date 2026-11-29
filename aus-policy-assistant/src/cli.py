"""Ask the AUS policy assistant from the terminal.

    python -m src.cli "can I get kicked out for low GPA?"
    python -m src.cli --level graduate --show-passages "how long can I stay on probation?"
    python -m src.cli            # interactive: type questions; "graduate" or
                                 # "undergraduate" re-asks the last one; "quit" exits
"""

import argparse

import ollama

from src.answer import Answer, answer_question
from src.retrieve import LEVELS


def print_answer(a: Answer, show_passages: bool = False) -> None:
    print(f"\n{a.text}\n")
    if a.note:
        print(f"Note: {a.note}\n")
    if a.citations:
        print("Sources:")
        for p in a.citations:
            print(f"  - {p.title}, {p.section}\n    {p.url}")
    if show_passages:
        print(f"\nRetrieved passages ({a.level}):")
        for n, p in enumerate(a.passages, start=1):
            print(f"  [{n}] {p.score:.3f}  {p.id}\n      {p.text[:160]}...")
    reason = f", refused: {a.refusal_reason}" if a.refused else ""
    print(f"\n({a.seconds:.1f}s, level: {a.level}{reason})")


def ask(question: str, level, show_passages: bool) -> None:
    try:
        print_answer(answer_question(question, level), show_passages)
    except ConnectionError:
        print("Can't reach Ollama. Start it (open the Ollama app or run `ollama serve`).")
    except ollama.ResponseError as e:
        print(f"Ollama error: {e}")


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
    last = None
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("quit", "exit"):
            break
        if line.lower() in LEVELS:
            if last:
                ask(last, line.lower(), args.show_passages)
            else:
                print("Ask a question first.")
        elif line:
            last = line
            ask(line, args.level, args.show_passages)


if __name__ == "__main__":
    main()
