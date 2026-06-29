"""
Semantic Search Lab Starter Code

You will build a small semantic retrieval workflow that prepares documents,
embeds documents, embeds a query, compares similarity scores, and returns
ranked top-k results with source information.

The test suite uses a deterministic fake embedding model so grading does not
depend on Ollama, internet access, or a specific model output. Your code should
work with any object that has an .embed(text) method returning a list of numbers.

Optional: You can use OllamaEmbeddingModel locally to try your workflow with
a real embedding model after your pytest tests pass.
"""

from __future__ import annotations

from typing import Any, Protocol


REQUIRED_DOCUMENT_FIELDS = ("id", "title", "category", "summary", "source")


DEFAULT_DOCUMENTS = [
    {
        "id": "DOC-101",
        "title": "Resetting a Forgotten Password",
        "category": "account",
        "summary": (
            "Explains how users can change or reset their account password "
            "after identity verification."
        ),
        "source": "platform-docs/account/password-reset",
        "tags": ["password", "account", "verification"],
    },
    {
        "id": "DOC-102",
        "title": "Fixing Invalid API Authentication Tokens",
        "category": "api",
        "summary": (
            "Explains how to resolve API calls blocked by expired, missing, "
            "or malformed bearer credentials."
        ),
        "source": "platform-docs/api/authentication-tokens",
        "tags": ["api", "authentication", "credentials"],
    },
    {
        "id": "DOC-103",
        "title": "Understanding Monthly Billing Limits",
        "category": "billing",
        "summary": (
            "Explains how usage limits affect invoices, monthly plans, "
            "and account upgrades."
        ),
        "source": "platform-docs/billing/monthly-limits",
        "tags": ["billing", "invoice", "plan"],
    },
    {
        "id": "DOC-104",
        "title": "Troubleshooting Slow Dashboard Loading",
        "category": "performance",
        "summary": (
            "Explains common causes of slow page loads, dashboard latency, "
            "and client-side rendering delays."
        ),
        "source": "platform-docs/performance/dashboard-loading",
        "tags": ["dashboard", "performance", "latency"],
    },
    {
        "id": "DOC-105",
        "title": "Updating User Profile Settings",
        "category": "account",
        "summary": (
            "Explains how users can update email, display name, "
            "notification preferences, and profile details."
        ),
        "source": "platform-docs/account/profile-settings",
        "tags": ["profile", "settings", "email"],
    },
]


class EmbeddingModel(Protocol):

    def embed(self, text: str) -> list[float]:
        ...


class OllamaEmbeddingModel:

    def __init__(self, model_name: str = "embeddinggemma"):
        self.model_name = model_name

    def embed(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                "The ollama package is required to use OllamaEmbeddingModel."
            ) from exc

        response = ollama.embeddings(model=self.model_name, prompt=text)
        return response["embedding"]


def build_search_text(document: dict[str, Any]) -> str:

    parts = [
        document["title"],
        document["category"],
        document["summary"]
    ]

    if "tags" in document:
        parts.extend(document["tags"])

    return " ".join(parts)


def prepare_documents(raw_documents: list[dict[str, Any]]) -> list[dict[str, Any]]:

    if len(raw_documents) == 0:
        raise ValueError("Document list cannot be empty.")

    prepared_documents = []

    for document in raw_documents:

        for field in REQUIRED_DOCUMENT_FIELDS:
            if field not in document:
                raise ValueError(f"Missing required field: {field}")

        new_document = document.copy()
        new_document["text"] = build_search_text(document)

        prepared_documents.append(new_document)

    return prepared_documents


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    dot_product = 0

    for a, b in zip(vector_a, vector_b):
        dot_product += a * b

    magnitude_a = 0
    for value in vector_a:
        magnitude_a += value * value

    magnitude_b = 0
    for value in vector_b:
        magnitude_b += value * value

    magnitude_a = magnitude_a ** 0.5
    magnitude_b = magnitude_b ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def embed_documents(
    prepared_documents: list[dict[str, Any]],
    embedding_model: EmbeddingModel,
) -> list[dict[str, Any]]:

    embedded_documents = []

    for document in prepared_documents:

        if "text" not in document:
            raise ValueError("Prepared document is missing text field.")

        new_document = document.copy()
        new_document["embedding"] = embedding_model.embed(document["text"])

        embedded_documents.append(new_document)

    return embedded_documents


def rank_documents(
    query: str,
    embedded_documents: list[dict[str, Any]],
    embedding_model: EmbeddingModel,
    top_k: int = 3,
) -> list[dict[str, Any]]:

    if not isinstance(query, str) or query.strip() == "":
        raise ValueError("Query cannot be empty.")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_embedding = embedding_model.embed(query)

    results = []

    for document in embedded_documents:

        score = cosine_similarity(
            query_embedding,
            document["embedding"]
        )

        results.append({
            "id": document["id"],
            "title": document["title"],
            "category": document["category"],
            "summary": document["summary"],
            "source": document["source"],
            "score": score
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]


def semantic_search(
    query: str,
    raw_documents: list[dict[str, Any]],
    embedding_model: EmbeddingModel,
    top_k: int = 3,
) -> list[dict[str, Any]]:

    prepared_documents = prepare_documents(raw_documents)

    embedded_documents = embed_documents(
        prepared_documents,
        embedding_model
    )

    results = rank_documents(
        query,
        embedded_documents,
        embedding_model,
        top_k
    )

    return results


def main() -> None:

    embedder = OllamaEmbeddingModel()
    query = "Why does the mobile app say my token is expired?"

    results = semantic_search(
        query=query,
        raw_documents=DEFAULT_DOCUMENTS,
        embedding_model=embedder,
        top_k=3,
    )

    for index, result in enumerate(results, start=1):
        print(f"{index}. {result['title']} | score={result['score']:.4f}")
        print(f"   Source: {result['source']}")
        print(f"   Summary: {result['summary']}")


if __name__ == "__main__":
    main()