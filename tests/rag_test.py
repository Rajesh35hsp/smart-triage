"""Quick command-line check for policy ingestion and semantic retrieval."""

from backend.rag import ingest_policies, retrieve_relevant_policies


def main() -> None:
    """Index policies and verify a damaged-electronics query finds its policy."""
    count = ingest_policies()
    print("Indexed policies:", count)

    hits = retrieve_relevant_policies(
        "My headphones arrived broken and cracked",
        top_k=2,
    )
    if not hits:
        raise RuntimeError("Policy retrieval returned no matches.")

    expected_policy_id = "POL-001"
    if not any(hit["policy_id"] == expected_policy_id for hit in hits):
        raise AssertionError(
            f"Expected {expected_policy_id} among the top policy matches."
        )

    top_match = hits[0]
    print(
        "Top match:",
        top_match["policy_id"],
        "| Similarity:",
        top_match["similarity_score"],
        "| Title:",
        top_match["title"],
    )


if __name__ == "__main__":
    main()
