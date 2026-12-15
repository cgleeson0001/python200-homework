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
    # Step 4 Reflection:
    # The assistant answered all five questions confidently and gave
    # clear, detailed responses that appeared accurate based on the
    # Groundwork Coffee documents.
    #
    # It correctly identified the weekend hours as 8 AM to 5 PM,
    # listed oat, almond, and soy milk as dairy-free options,
    # explained the loyalty program, described how the company
    # started, and provided information about catering and wholesale.
    #
    # What surprised me was that the top retrieved source was not
    # always the most relevant document. For example, the weekend
    # hours question ranked our_story.txt above faq.txt, even though
    # the FAQ contained the hours.
    #
    # The loyalty question also had a relatively low top similarity
    # score of 0.29, but the assistant still produced a useful answer.
    #
    # Overall, the responses sounded confident and helpful, but
    # the results showed that retrieval quality is not always perfect.
    # --- Step 5: Find a failure ---
    failure_question = "What was Groundwork Coffee's exact total revenue last month?"
    failure = query_engine.query(failure_question)
    print("\nFailure-test question:", failure_question)
    print("Full answer:", failure)
    show_sources(failure)
    # Step 5 - Failure Analysis:
    # I asked: "What was Groundwork Coffee's exact total revenue
    # last month?"
    #
    # The assistant could not provide an answer because the documents
    # did not contain monthly revenue figures. Instead, it retrieved
    # information from our_story.txt, menu.txt, and
    # wholesale_catering.txt, which did not answer the question.
    #
    # The assistant responded that the exact revenue was not provided
    # in the available information.
    #
    # Its tone changed from detailed and confident to brief and
    # cautious. It acknowledged the missing information instead
    # of making up a number.
    #
    # To improve the system, I would add relevant financial documents
    # and use a similarity threshold to prevent unrelated documents
    # from being treated as useful evidence.

if __name__ == "__main__":
    main()


# --- Step 6: Reflection ---
#
# 1. How does LlamaIndex compare to hand-rolled or keyword RAG?
#
# LlamaIndex required less custom code because it handled document
# loading, embeddings, indexing, retrieval, and query generation.
# A hand-rolled RAG system would require more lines of code to
# implement these steps manually. Keyword RAG can be simpler,
# but it relies on matching words rather than semantic meaning.
#
# 2. What is another use case outside a coffee shop?
#
# I would use RAG in healthcare to help employees find answers
# about internal policies, procedures, and program guidelines.
# It could retrieve relevant information from company documents
# and provide answers grounded in those sources.
#
# 3. What is one failure mode RAG cannot fully prevent?
#
# RAG cannot completely prevent hallucinations. Even when
# relevant documents are retrieved, the language model may
# misinterpret information or generate unsupported conclusions.
# Missing, outdated, or irrelevant documents can also lead
# to incorrect or incomplete answers.