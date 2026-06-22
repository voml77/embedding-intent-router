"""
EmbeddingIntentRouter – Interactive Demo

Shows how the router classifies different user inputs
into intents using only sentence embeddings + cosine similarity.

Run:
    python demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from embedding_router import EmbeddingRouter


def print_separator(char="─", width=72):
    print(char * width)


def print_decision(label, decision):
    print(f"  Input:      {decision.input_text}")
    print(f"  Intent:     {decision.intent}  "
          f"(confidence: {decision.confidence:.2%})")
    print(f"  Accepted:   {decision.accepted}")
    print(f"  Latency:    {decision.latency_s:.2f}s")
    print(f"  Top scores:")
    for intent, score in sorted(
        decision.scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:5]:
        bar = "█" * int(score * 40)
        print(f"    {intent:20s}  {score:.2%}  {bar}")
    print()


def main():
    print()
    print("  ⚡ EmbeddingIntentRouter – Demo")
    print("  Intent classification without LLM")
    print()

    router = EmbeddingRouter()

    test_cases = [
        # (label, input_text)
        ("💬 Smalltalk", "Hallo, wie geht es dir heute?"),
        ("📋 Project", "Wo stehen wir mit dem Projekt? Fasse den Stand zusammen."),
        ("🔍 Code Review", "Kannst du mir bitte diese Python-Datei reviewen?"),
        ("🐛 Debugging", "Ich bekomme einen Traceback, hilf mir beim Debuggen."),
        ("📁 File Op", "Bitte lege eine neue Konfigurationsdatei an."),
        ("🧠 Memory", "Merke dir diese Einstellung für später."),
        ("🌐 Online", "Recherchiere online nach der aktuellen Version."),
        ("🔒 Privacy", "Ist das datenschutzkonform? Prüfe die Sicherheit."),
        ("🏗️ Architecture", "Wie sollte die Systemarchitektur aufgebaut sein?"),
    ]

    for label, text in test_cases:
        print_separator()
        print(f"  {label}")
        print_separator()
        decision = router.classify(text)
        print_decision(label, decision)

    print_separator("=")
    print("  ✅ Demo complete – all intents classified locally.")
    print()


if __name__ == "__main__":
    main()