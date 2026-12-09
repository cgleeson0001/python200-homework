"""Week 5: Chat Completions, prompting patterns, and local-model comparison.

Run after installing openai and python-dotenv and setting OPENAI_API_KEY.
API requests may incur usage charges; this script makes multiple calls.
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY in a local .env file before running.")
client = OpenAI()
MODEL = "gpt-4o-mini"


def ask(prompt: str, *, system: str | None = None, **options) -> str:
    """Return text from a simple chat completion."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(model=MODEL, messages=messages, **options)
    return response.choices[0].message.content or ""


# --- Completions API ---
# API Q1
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is one thing that makes Python a good language for beginners?"}],
)
print("API Q1 response:", response.choices[0].message.content)
print("API Q1 model:", response.model)
print("API Q1 total tokens:", response.usage.total_tokens if response.usage else "unavailable")

# API Q2
prompt = "Suggest a creative name for a data engineering consultancy."
temperatures = [0, 0.7, 1.5]
for temperature in temperatures:
    print(f"API Q2 temperature={temperature}: {ask(prompt, temperature=temperature)}")
# Higher temperatures usually produce more varied or surprising names.
# Temperature 0 is my choice when consistency matters, although even then
# API responses are not guaranteed to be exactly reproducible.

# API Q3
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Give me a one-sentence fun fact about pandas (the animal, not the library)."}],
    n=3,
    temperature=1.0,
)
for i, choice in enumerate(response.choices, 1):
    print(f"API Q3 variation {i}:", choice.message.content)

# API Q4
print("API Q4 short answer:", ask("Explain how neural networks work in detail.", max_tokens=15))
# The output should be truncated because only 15 output tokens are allowed.
# A token limit helps control cost and latency, but may cut a sentence short.


# --- System Messages and Personas ---
# System Q1
question = "I don't understand what a list comprehension is."
print("System Q1 patient tutor:", ask(
    question,
    system="You are a patient, encouraging Python tutor. Explain things simply and end with encouragement.",
))
print("System Q1 strict reviewer:", ask(
    question,
    system="You are a concise senior code reviewer. Use precise technical language and one example; avoid pep talks.",
))
# The system role changes tone, detail, and style even for the same question.

# System Q2
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "My name is Jordan and I'm learning Python."},
    {"role": "assistant", "content": "Nice to meet you, Jordan! Python is a great choice. What would you like to work on?"},
    {"role": "user", "content": "Can you remind me what my name is?"},
]
response = client.chat.completions.create(model=MODEL, messages=messages)
print("System Q2 remembered name:", response.choices[0].message.content)
# The model has no stored memory; Jordan's name appears in the history we sent.


# --- Prompt Engineering ---
reviews = [
    "The onboarding process was smooth and the team was welcoming.",
    "The software crashes constantly and support never responds.",
    "Great price, but the documentation is nearly impossible to follow.",
]
reviews_text = "\n".join(f"Review {i}: {review}" for i, review in enumerate(reviews, 1))

def print_review_results(title: str, instructions: str) -> None:
    """Print one line per review, as requested by the exercise."""
    response = ask(instructions + "\n\n" + reviews_text +
                   "\nReturn exactly three lines: 'Review N: sentiment'.")
    print(f"{title}:\n{response}")


# Prompt Q1: zero-shot
print_review_results("Prompt Q1 zero-shot", "Classify each review as positive, negative, or mixed.")

# Prompt Q2: one-shot
print_review_results("Prompt Q2 one-shot", """Classify each review as positive, negative, or mixed.
Example:
Review: "Fast shipping but the item arrived damaged."
Sentiment: mixed""")
# The example should make the output labels and formatting more consistent.

# Prompt Q3: few-shot
print_review_results("Prompt Q3 few-shot", """Classify each review as positive, negative, or mixed.
Examples:
Review: "Friendly support and an easy setup." Sentiment: positive
Review: "Nothing worked and the help desk ignored me." Sentiment: negative
Review: "Fast shipping but the item arrived damaged." Sentiment: mixed""")
# Zero-shot is quick for clear tasks; one-shot demonstrates a desired format;
# few-shot is useful when the categories or output style need more guidance.

# Prompt Q4: step-by-step calculation
salary_question = """A data engineer earns $85,000 per year. She gets a 12% raise,
then 6 months later takes a new job that pays $7,500 more per year than her
post-raise salary. Show the arithmetic step by step, then label FINAL ANSWER."""
print("Prompt Q4 salary calculation:\n", ask(salary_question))
# Breaking the calculation into explicit arithmetic can make intermediate
# mistakes easier to spot. The correct final annual salary is $102,700.

# Prompt Q5: structured JSON
review = ("I've been using this tool for three months. It handles large datasets well, "
          "but the UI is clunky and the export options are limited.")
raw = ask("Analyze the review below. Return ONLY valid JSON with keys sentiment, "
          "confidence (number from 0 to 1), and reason (one sentence).\n"
          f"Review: ```{review}```", response_format={"type": "json_object"})
print("Prompt Q5 raw JSON:", raw)
try:
    parsed = json.loads(raw)
    print("Prompt Q5 sentiment:", parsed["sentiment"])
    print("Prompt Q5 confidence:", parsed["confidence"])
    print("Prompt Q5 reason:", parsed["reason"])
except (json.JSONDecodeError, KeyError, TypeError) as error:
    print("Prompt Q5 could not parse JSON:", error, "Raw:", raw)

# Prompt Q6: delimiters
user_text = ("First boil a pot of water. Once boiling, add a handful of salt and the "
             "pasta. Cook for 8-10 minutes until al dente. Drain and toss with your sauce of choice.")
def format_or_reject(text: str) -> str:
    prompt = f'''You will be given text inside triple backticks.
If it contains step-by-step instructions, rewrite them as a numbered list.
If it does not contain instructions, respond with exactly: "No steps provided."

```{text}```'''
    return ask(prompt, temperature=0)

print("Prompt Q6 instructions:", format_or_reject(user_text))
print("Prompt Q6 ordinary prose:", format_or_reject(
    "The city library has tall windows and a quiet reading room."))
# Delimiters distinguish user-provided content from instructions and reduce
# the risk of the model confusing quoted text for a command.


# --- Local Models with Ollama ---
# Ollama Q1
# Run separately in your terminal:
# ollama run qwen3:0.6b "Explain what a large language model is in two sentences."
print("Ollama Q1 OpenAI response:", ask(
    "Explain what a large language model is in two sentences."))
# """
# --- Ollama Q1: Local vs OpenAI Model ---
#
# Ollama output:
# A large language model is a complex AI system that can understand
# and generate human-like text, enabling tasks like writing,
# research, or creative thinking. It's based on vast datasets
# and trained on millions of documents, allowing it to learn
# patterns and make predictions with minimal human input.
#
# Another sentence: These models process vast amounts of
# information in real time, making them powerful for tasks
# like language translation, content creation, or problem-solving.
#
# Reflection:
# Both models explained what an LLM is in understandable terms.
# OpenAI gave a more concise response that followed the
# two-sentence request. Ollama showed a thinking section and
# generated an extra sentence.
# One advantage of Ollama is that I can run it locally.
# One disadvantage is that local models use my computer's
# resources and may not follow instructions as consistently.
# """
# Then compare the actual outputs. Local models work without sending prompts
# to an external API but need local compute and may be less capable.
