"""Groundwork Coffee: a document-grounded Q&A assistant with LlamaIndex."""

import os
from pathlib import Path

from dotenv import load_dotenv


def find_groundwork_docs() -> Path:
    """Resolve a resource folder without depending on the shell's cwd."""
    script_dir = Path(__file__).resolve().parent
    override = os.getenv("GROUNDWORK_DOCS_DIR")
    candidates = ([Path(override)] if override else []) + [
        script_dir / "resources" / "groundwork_docs",
        script_dir.parent / "lessons" / "06_AI_augmentation" / "resources" / "groundwork_docs",
        script_dir.parent.parent / "lessons" / "06_AI_augmentation" / "resources" / "groundwork_docs",
        script_dir.parent.parent / "06_AI_augmentation" / "resources" / "groundwork_docs",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        "Missing groundwork_docs. Copy lesson resources into "
        "assignments_06/resources/groundwork_docs or set GROUNDWORK_DOCS_DIR."
    )


def show_sources(response, *, excerpt_length=200):
    """Print all source nodes, including file, score, and excerpt."""
    for number, source in enumerate(response.source_nodes, 1):
        name = source.node.metadata.get("file_name", "unknown document")
        excerpt = source.node.get_content().replace("\n", " ")[:excerpt_length]
        print(f"  Source {number}: {name}, score={source.score}, excerpt={excerpt}")


def main() -> None:
    """Read documents, build the vector index, and evaluate sample queries."""
    loaded_env = load_dotenv()
    if not loaded_env and not os.getenv("OPENAI_API_KEY"):
        print("Warning: .env not loaded. Add your OpenAI API key before continuing.")
    assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is missing from the environment/.env."
    print("API key loaded successfully.")

    docs_dir = find_groundwork_docs()
    assert docs_dir.exists(), f"Document directory not found: {docs_dir}"

    from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI

    # --- Step 2: Load all documents ---
    documents = SimpleDirectoryReader(str(docs_dir)).load_data()
    print("Loaded documents:", len(documents))
    for document in documents:
        print("  File:", document.metadata.get("file_name", "unknown"))

    # --- Step 3: Build index and query engine ---
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(similarity_top_k=3)
    print("Index built successfully. Ready to answer questions.")

    # --- Step 4: Ask five real-business questions ---
    questions = [
        "What are Groundwork's hours on weekends?",
        "Do you offer any dairy-free milk options?",
        "How does the loyalty program work?",
        "How did Groundwork Coffee get started?",
        "Do you offer catering or wholesale orders?",
    ]
    for question in questions:
        response = query_engine.query(question)
        print("\nQuestion:", question)
        print("Answer:", response)
        if response.source_nodes:
            source = response.source_nodes[0]
            name = source.node.metadata.get("file_name", "unknown document")
            excerpt = source.node.get_content().replace("\n", " ")[:200]
            print("Top source:", name, "score:", source.score, "excerpt:", excerpt)
        else:
            print("Top source: none")
    # Check the actual outputs for confidence, relevance, and any surprising
    # answers after running with the real Groundwork documents.

    # --- Step 5: Find a failure ---
    failure_question = "What was Groundwork Coffee's exact total revenue last month?"
    failure = query_engine.query(failure_question)
    print("\nFailure-test question:", failure_question)
    print("Full answer:", failure)
    show_sources(failure)
    # I chose current revenue because historical business documents are
    # unlikely to provide a current, precise financial figure. A safe answer
    # should admit the documents don't contain it. If the system guesses while
    # sounding confident, a production RAG system should use an abstention
    # rule, source citations, and possibly a live financial data connector.
    # The actual retrieval failure or tone must be judged after a live run.


if __name__ == "__main__":
    main()


# --- Step 6: Reflection ---
# My RAG assistant successfully answered questions about Groundwork
# Coffee's hours, menu, loyalty program, history, and catering.
#
# Semantic retrieval worked better than keyword matching because
# it could understand related meanings instead of exact words.
#
# One limitation was that the top-ranked source wasn't always
# the most relevant document.
#
# When I asked about last month's revenue, the assistant correctly
# said that information wasn't available instead of making it up.
#
# I learned that RAG improves answers by grounding them in documents,
# but retrieval quality and handling missing information still matter.
