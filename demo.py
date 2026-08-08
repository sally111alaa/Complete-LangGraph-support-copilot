"""
Support Copilot CLI demo.

Run with:
    python demo.py

Each request starts a fresh graph invocation (no persistent conversation
memory), which keeps the POC simple and easy to reason about.
"""

from app.graph import build_graph
from app.logging_config import get_logger

logger = get_logger("demo")


def main() -> None:
    print("Support Copilot")
    print()
    print("Type your support question.")
    print("Type 'exit' to quit.")
    print()

    graph = build_graph()

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        print()
        result = graph.invoke({"user_input": user_input, "logs": []})
        print()
        print("Copilot:")
        print(result.get("final_response", "(no response produced)"))
        print()


if __name__ == "__main__":
    main()
