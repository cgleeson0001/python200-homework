"""Week 10 warmup: ML, LLMs, incremental processing, and retry handling."""


# ML/LLM Q1:
# The trained ML classifier is suited to the good/skip decision because
# it learns patterns from labeled weather data and returns consistent
# binary predictions with probabilities.
# The LLM is suited to writing explanations because it can turn weather
# measurements and a model prediction into natural language.
# If we swapped them, the LLM could guess inconsistent binary labels,
# while a classification model could not generate useful free-text advice.


# ML/LLM Q2:
# Date conversion: deterministic code, because parsing a known date format
# does not require learning from data.
# Job classification: ML, because labeled job descriptions can train a
# consistent category predictor.
# Churn prediction: ML, because historical customer outcomes can train
# a probabilistic prediction model.
# City-name normalization: deterministic code with a reference lookup,
# because known city aliases should map to standardized names reliably.
# Revenue summing: deterministic code, because arithmetic should be exact.


# Prompt Q1:
TWO_SENTENCE_SYSTEM_PROMPT = (
    "Write exactly two sentences. "
    "In the first sentence, state whether the person should run outdoors "
    "based on the supplied ML prediction. "
    "In the second sentence, explain the recommendation using the "
    "temperature, precipitation, and wind measurements."
)

# Validation change:
# The original prompt required exactly one sentence.
# For this alternative, validation should require exactly two sentences,
# confirm that the first agrees with the ML label, and reject responses
# with missing reasoning or additional sentences.


# Prompt Q2:
# Use call_with_retry in production for temporary failures such as API
# timeouts, rate limits, or transient network errors.
# Retries help the pipeline recover without losing an entire batch.
# For production, I would use exponential backoff and jitter and avoid
# retrying permanent errors such as invalid credentials.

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
