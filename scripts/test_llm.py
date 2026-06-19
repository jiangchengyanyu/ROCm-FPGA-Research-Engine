"""Test LLM connectivity — verifies your local machine can reach the H100 vLLM server.

Usage:
    python scripts/test_llm.py              # quick health + test query
    python scripts/test_llm.py --chat       # interactive chat mode
"""

import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.llm import LLM, LLMError


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Test LLM connectivity")
    parser.add_argument("--chat", action="store_true", help="Interactive chat mode")
    args = parser.parse_args()

    print("Connecting to LLM server...")
    llm = LLM.from_yaml()
    print(f"  URL:   {llm.config.base_url}")
    print(f"  Model: {llm.config.model_name}")

    # Health check
    if llm.health_check():
        print("  Status: OK\n")
    else:
        print("  Status: UNREACHABLE")
        print("  Check that vLLM is running on the H100 and the IP is correct.")
        return

    # Single test query
    print("Test query: '用两句话介绍FPGA'\n")
    try:
        reply = llm.chat([{"role": "user", "content": "用两句话介绍FPGA"}], max_tokens=150)
        print(f"Response: {reply}")
        print("\n--- LLM connection verified! ---")
    except LLMError as e:
        print(f"[ERROR] {e}")

    # Interactive chat
    if args.chat:
        print("\n=== Interactive Chat Mode (type 'quit' to exit) ===")
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                break
            try:
                reply = llm.chat([{"role": "user", "content": user_input}])
                print(f"LLM: {reply}")
            except LLMError as e:
                print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
