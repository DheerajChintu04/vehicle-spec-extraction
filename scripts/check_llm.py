"""Session 1 - Check that your LLM key works and list the live models.

Run from the project root:
    python scripts/check_llm.py
"""

from openai import OpenAI

from specx.config import LLM_API_KEY, LLM_BASE_URL, LLM_DEV_MODEL, LLM_MODEL


def main() -> None:
    if not LLM_API_KEY or LLM_API_KEY == "your_key_here":
        raise SystemExit("No key found. Copy .env.example to .env and paste your key into LLM_API_KEY.")

    # The OpenAI SDK works with any OpenAI-compatible provider; base_url picks which one.
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    print(f"Provider: {LLM_BASE_URL}\n")

    # 1. Which models can this key use right now? (Never trust a tutorial - ask the API.)
    model_ids = sorted(m.id for m in client.models.list().data)
    print("Models available to your key:")
    for mid in model_ids:
        tag = "  <-- LLM_MODEL" if mid == LLM_MODEL else "  <-- LLM_DEV_MODEL" if mid == LLM_DEV_MODEL else ""
        print(f"  {mid}{tag}")

    missing = [m for m in (LLM_MODEL, LLM_DEV_MODEL) if m not in model_ids]
    if missing:
        print(f"\nWARNING: not available on this key: {missing}. Pick from the list above and set it in .env")
        return

    # 2. One tiny test call to each configured model.
    for model in (LLM_DEV_MODEL, LLM_MODEL):
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0,   # most deterministic output; we need repeatable extraction later
            max_tokens=300,  # gpt-oss "thinks" before answering, and thinking tokens count here
        )
        usage = reply.usage
        print(f"\n{model}: {reply.choices[0].message.content!r}  "
              f"(tokens in={usage.prompt_tokens}, out={usage.completion_tokens})")
    print("\nLLM provider is working.")


if __name__ == "__main__":
    main()
