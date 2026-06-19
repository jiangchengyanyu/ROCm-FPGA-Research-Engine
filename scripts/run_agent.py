"""Run the FPGA Knowledge Agent — interactive or single-query mode.

Usage:
    python scripts/run_agent.py                         # interactive multi-turn
    python scripts/run_agent.py "FPGA怎么加速Transformer"  # single query
    python scripts/run_agent.py --verbose               # show tool calls

Interactive commands:
    /new     — start a new session (clear history)
    /verbose — toggle verbose mode
    /help    — show available commands
    quit/exit/q — exit
"""

import asyncio
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.agent import Agent


def print_separator(char: str = "-") -> None:
    print(f"\n{char * 50}")


async def run_query(agent: Agent, query: str, verbose: bool = False) -> None:
    print(f"\nQuery: {query}")
    print("Thinking...")
    answer = await agent.run(query, verbose=verbose)
    print_separator()
    print(f"Answer:\n{answer}")
    print_separator()


async def interactive(verbose: bool = False) -> None:
    agent = Agent()
    print("FPGA Knowledge Agent — Multi-turn mode")
    print("Type /new for new session, /verbose to toggle, quit/exit/q to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue

        lower = query.lower()

        if lower in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        if lower == "/new":
            agent.new_session()
            print("[Session cleared — starting fresh]\n")
            continue

        if lower == "/verbose":
            verbose = not verbose
            print(f"[Verbose: {'ON' if verbose else 'OFF'}]\n")
            continue

        if lower == "/help":
            print("Commands: /new /verbose /help | quit/exit/q")
            print("Just type your FPGA question to start.\n")
            continue

        if lower == "/history":
            print(f"Session: {agent.memory.turn_count} turns, {len(agent.memory.messages)} messages\n")
            continue

        await run_query(agent, query, verbose=verbose)


async def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="FPGA Knowledge Agent")
    parser.add_argument("query", nargs="*", help="Single query to run")
    parser.add_argument("--verbose", action="store_true", help="Show tool execution details")
    args = parser.parse_args()

    if args.query:
        agent = Agent()
        await run_query(agent, " ".join(args.query), verbose=args.verbose)
    else:
        await interactive(verbose=args.verbose)


if __name__ == "__main__":
    asyncio.run(main())
