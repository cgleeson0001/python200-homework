"""Week 6: RAG concepts, keyword retrieval, and LlamaIndex evaluation.

For LlamaIndex, set OPENAI_API_KEY in an uncommitted .env file and make the
Brightleaf PDFs available in the course resources folder.
"""

from pathlib import Path
import os
import string

from dotenv import load_dotenv

if load_dotenv():
    print("API key loaded successfully.")
else:
    print("Warning: could not load API key. Check your .env file.")


# --- RAG Concepts ---
# Concepts Q1
# A: RAG, because internal policy PDFs change quarterly. Retrieval can ground
#    answers in the current documents without retraining the model each time.
# B: Fine-tuning, because 3,000 examples can teach a distinctive recurring
#    brand voice. A clear style prompt could be tried first as a cheaper baseline.
# C: Prompt engineering, because a short, one-off report can be included
#    directly in the prompt without maintaining an index or custom model.

# Concepts Q2
# Confidently wrong answers can sound verified and discourage fact checking.
# For example, an assistant might confidently cite an outdated medication
# instruction, causing someone to make an unsafe decision. An honest "I'm not
# sure" tells the reader to consult a trustworthy source. Tone changes trust.

# Concepts Q3 (correct pipeline order)
steps = [
    "Extract text from source documents",  # 1. Read searchable text from files.
    "Split text into chunks",             # 2. Divide long documents into short passages.
    "Convert text chunks into embeddings", # 3. Convert passages into meaning vectors.
    "Receive the user's query",           # 4. Accept the question to answer.
    "Embed the user's query",             # 5. Convert the question into a vector.
    "Retrieve the most relevant chunks",  # 6. Search for similar document passages.
    "Inject retrieved chunks into the prompt", # 7. Provide evidence to the model.
    "Generate a response from the LLM",   # 8. Compose an answer from the evidence.
]
for number, step in enumerate(steps, 1):
    print(f"Concepts Q3 step {number}: {step}")


# --- Keyword RAG ---
# Use the lesson's function exactly as provided.
def simple_keyword_retrieval(query, documents, verbose=True):
    """Keyword retrieval using token overlap scoring."""
    stopwords = {
        "a", "an", "the", "and", "or", "in", "on", "of", "for", "to", "is",
        "are", "was", "were", "by", "with", "at", "from", "that", "this",
        "as", "be", "it", "its", "their", "they", "we", "you", "our"
    }
    translator = str.maketrans("", "", string.punctuation)

    query_words = {
        w.translate(translator)
        for w in query.lower().split()
        if w not in stopwords
    }
    if verbose:
        print(f"\nQuery tokens (filtered): {sorted(query_words)}")

    scores = []
    for name, content in documents.items():
        content_words = {
            w.translate(translator)
            for w in content.lower().split()
            if w not in stopwords
        }
        overlap = query_words & content_words
        score = len(overlap)
        scores.append((score, name, content))
        if verbose:
            print(f"[{name}] overlap={score} -> {sorted(overlap)}")

    scores.sort(reverse=True)
    best = next(((name, content) for score, name, content in scores if score > 0), None)
    if best:
        if verbose:
            print(f"\nSelected best match: {best[0]}")
        return [best]
    else:
        if verbose:
            print("\nNo overlapping keywords found.")
        return [("None found", "No relevant content.")]


documents = {
    "menu.txt": "We serve espresso, lattes, cappuccinos, and cold brew. Pastries include croissants and muffins baked fresh daily. Oat milk and almond milk are available.",
    "hours.txt": "We are open Monday through Friday from 7am to 7pm. On weekends we open at 8am and close at 5pm. We are closed on Thanksgiving and Christmas Day.",
    "hiring.txt": "We are currently hiring baristas and shift supervisors. Send your resume to jobs@groundworkcoffee.com.",
    "loyalty.txt": "Join our loyalty program to earn one point per dollar spent. Redeem 100 points for a free drink of your choice.",
}

# Keyword Q1
selected = simple_keyword_retrieval("What are your hours on weekends?", documents, verbose=True)
print("Keyword Q1 selected:", selected[0][0])
# Surprisingly, loyalty.txt is selected, not hours.txt. The query includes
# "your", which matches loyalty.txt and hiring.txt, while "weekends" matches
# hours.txt. All three get score 1, and scores.sort(reverse=True) breaks ties
# by filename, putting loyalty.txt first. This is a limitation of simple RAG.

# Keyword Q2
selected = simple_keyword_retrieval("Do you have anything without caffeine?", documents, verbose=True)
print("Keyword Q2 selected:", selected[0][0])
# It returns no match despite menu.txt being the logical place to check.
# No document uses "caffeine" or "without". Semantic retrieval can connect
# different wordings, although it cannot invent a decaf offering not listed.

# Keyword Q3: prediction BEFORE executing: "None found". No document contains
# the exact words "sign", "up", or "rewards"; loyalty has related concepts
# but uses "join" and "points". This illustrates a synonym failure.
selected = simple_keyword_retrieval("How do I sign up for rewards?", documents, verbose=True)
print("Keyword Q3 selected:", selected[0][0])
# This confirms the prediction: lexical overlap misses relevant synonyms.


# --- Semantic RAG Concepts ---
# Semantic Q1
# 1. An embedding is a list of numbers that represents a text's meaning so
#    a computer can compare it with other passages.
# 2. The chunk at 0.85 is more similar than the one at 0.30; cosine similarity
#    measures alignment between the vectors, not proof of factual accuracy.
# 3. Embeddings can place phrases with similar meanings near one another even
#    when the phrases use different exact words.

# Semantic Q2
# | Feature                 | Keyword RAG             | Semantic RAG               |
# |-------------------------|-------------------------|----------------------------|
# | What is compared?       | Exact word overlap      | Embedding vector similarity|
# | What is retrieved?      | Full document           | Relevant text chunks       |
# | Can it handle synonyms? | No                      | Often yes                  |
# | Storage format          | Plain text dictionary   | Vector index / store       |
# | Relevance score         | Keyword overlap count   | Cosine/vector similarity   |


# --- LlamaIndex ---
def find_brightleaf_pdfs() -> Path:
    """Find lesson resources from common course-folder layouts."""
    script_dir = Path(__file__).resolve().parent
    override = os.getenv("BRIGHTLEAF_PDFS_DIR")
    candidates = ([Path(override)] if override else []) + [
        script_dir / "resources" / "brightleaf_pdfs",
        script_dir.parent / "lessons" / "06_AI_augmentation" / "resources" / "brightleaf_pdfs",
        script_dir.parent.parent / "lessons" / "06_AI_augmentation" / "resources" / "brightleaf_pdfs",
        script_dir.parent.parent / "06_AI_augmentation" / "resources" / "brightleaf_pdfs",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        "Brightleaf PDFs not found. Copy brightleaf_pdfs to assignments_06/resources/ "
        "or set BRIGHTLEAF_PDFS_DIR to your lesson's PDF folder."
    )


def print_sources(response, max_chars=150):
    """Print the score and an excerpt from every retrieved node."""
    for i, source in enumerate(response.source_nodes, 1):
        excerpt = source.node.get_content().replace("\n", " ")[:max_chars]
        print(f"  Source {i}: similarity={source.score}; text={excerpt}")


def run_semantic_warmups() -> None:
    """Build an index, query it, and evaluate grounded answers."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for LlamaIndex warmups.")
    from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
    from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI

    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
    docs_dir = find_brightleaf_pdfs()
    loaded = SimpleDirectoryReader(str(docs_dir)).load_data()
    print("LlamaIndex loaded documents:", len(loaded))
    index = VectorStoreIndex.from_documents(loaded)
    engine = index.as_query_engine(similarity_top_k=3)

    # LlamaIndex Q1
    questions = [
        "What employee benefits does BrightLeaf offer?",
        "What are BrightLeaf's security policies?",
    ]
    for question in questions:
        result = engine.query(question)
        print("LlamaIndex Q1 question:", question)
        print("LlamaIndex Q1 answer:", result)
        print_sources(result)
       # Q1 Reflection:
    # Both questions were answered successfully using the Brightleaf PDFs.
    # The benefits answer covered insurance, retirement, parental leave,
    # and wellness programs. The security answer covered encryption,
    # access controls, incident response, and employee training.
    #
    # The responses were detailed, professional, and confident.
    # The highest-ranked source was relevant for both questions.
    # However, some lower-ranked sources contained unrelated information,
    # including partnerships and the mission statement.
    #
    # Overall, the answers were useful, but the retrieved context
    # included some unnecessary information.

    # LlamaIndex Q2
    for top_k in (1, 5):
        result = index.as_query_engine(similarity_top_k=top_k).query(questions[0])
        print(f"LlamaIndex Q2 top_k={top_k} answer:", result)
        print_sources(result)
   # Q2 Reflection:
    # Both top_k=1 and top_k=5 produced accurate answers about employee
    # benefits. With top_k=1, the assistant relied only on the employee
    # benefits document and gave a detailed, focused answer.
    #
    # With top_k=5, the assistant retrieved five sources, including
    # partnerships, the mission statement, earnings, and security.
    # These additional documents were mostly unrelated to the question.
    #
    # The final answers were very similar in content and tone.
    # Increasing top_k did not noticeably improve the answer.
    # In this case, top_k=1 was more focused and efficient.
    # LlamaIndex Q3
    challenging = "What is BrightLeaf's exact policy for employees bringing pets to work?"
    result = engine.query(challenging)
    print("LlamaIndex Q3 challenging question:", challenging)
    print("LlamaIndex Q3 answer:", result)
    print_sources(result)
    # Q3 Reflection:
    # I asked about Brightleaf's exact policy for employees bringing
    # pets to work. The documents did not contain this information.
    #
    # The assistant correctly responded that the provided information
    # did not include any details about a pets-at-work policy.
    # It did not invent a policy or pretend to know the answer.
    #
    # The response was brief, neutral, and more cautious than the
    # detailed answers to questions supported by the documents.
    # This demonstrated how RAG can help reduce hallucinations
    # when the requested information is unavailable.

    # LlamaIndex Q4: judge each response on faithfulness and relevance.
    judge = OpenAI(model="gpt-4o-mini", temperature=0)
    faithfulness = FaithfulnessEvaluator(llm=judge)
    relevancy = RelevancyEvaluator(llm=judge)
    for question in (questions[0], "What is BrightLeaf's stock price today?"):
        result = engine.query(question)
        faith = faithfulness.evaluate_response(query=question, response=result)
        relevant = relevancy.evaluate_response(query=question, response=result)
        print("LlamaIndex Q4 question:", question)
        print("  faithfulness score:", faith.score, "passing:", faith.passing)
        print("  relevancy score:", relevant.score, "passing:", relevant.passing)
# Q4 Reflection:
# The employee benefits question received a faithfulness score
# of 1.0 and a relevancy score of 1.0. Both evaluations passed.
# This suggests the answer was supported by the retrieved
# documents and addressed the question.
#
# The stock price question received a faithfulness score of 1.0
# but a relevancy score of 0.0. Faithfulness passed, while
# relevancy failed.
#
# The stock price was not available in the provided documents.
# This demonstrates that a response can be faithful to its
# retrieved context without adequately answering the question.
# Both metrics are important when evaluating a RAG system.

if __name__ == "__main__":
    run_semantic_warmups()
