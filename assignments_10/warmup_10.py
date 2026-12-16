"""Week 10 warmup: ML, LLMs, incremental processing, and retry handling."""

# Q1: A trained ML classifier produces a predictable label/probability from
# numeric weather features. An LLM produces natural-language recommendations.
# Use the classifier for the good/skip decision and the LLM for a short explanation.

# Q2: Incremental processing means only transforming dates that do not already
# exist in weather_enriched. It saves API calls, compute, and database writes.

# Q3: A vague prompt like "Describe today's weather" may produce long or
# inconsistent answers. A more specific two-sentence prompt is:
# "Write exactly one concise sentence suggesting whether to run outdoors today.
# Base the suggestion on the supplied weather measurements and classifier label."

import time


def call_with_retry(client, messages, max_retries=3):
    """Request a short LLM response; retry exceptions and return None on failure."""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini", messages=messages, max_tokens=80
            )
            return response.choices[0].message.content
        except Exception as exc:
            print(f"LLM attempt {attempt}/{max_retries} failed: {exc}")
            if attempt < max_retries:
                time.sleep(2)
    return None


if __name__ == "__main__":
    print("Week 10 warmup complete; see commented answers and call_with_retry().")
