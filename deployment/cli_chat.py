"""Simple CLI chat client for the self-hosted CoComply FastAPI server."""

from __future__ import annotations

import argparse
import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI client for CoComply self-hosted API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of FastAPI server.")
    parser.add_argument("--multi-turn", action="store_true", help="Send conversation history across turns.")
    args = parser.parse_args()

    with httpx.Client(trust_env=False, timeout=120.0) as client:
        health = client.get(f"{args.url}/health", timeout=5.0).json()
        print(f"Connected to CoComply SLM ({health['backend']} | {health['model']}) — type 'exit' to quit.")
        history: list[dict[str, str]] = []

        while True:
            try:
                q = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in {"exit", "quit"}:
                break

            payload = {"message": q, "history": history if args.multi_turn else []}
            resp = client.post(f"{args.url}/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            print(f"CoComply> {data['answer']}")
            print(f"  [{data['latency_ms']} ms | {data.get('tokens_generated', '?')} tokens]")
            if args.multi_turn:
                history.append({"role": "user", "content": q})
                history.append({"role": "assistant", "content": data["answer"]})


if __name__ == "__main__":
    main()
