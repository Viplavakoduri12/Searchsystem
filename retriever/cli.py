import argparse
from pathlib import Path

from retriever.core import Retriever, load_sample_docs


def run_query(query: str, top_k: int = 5) -> list[dict]:
    base = Path(__file__).resolve().parents[1]
    data_path = base / "data" / "sample_docs.json"
    docs = load_sample_docs(str(data_path))
    retriever = Retriever(docs)
    results = retriever.rank(query, top_k=top_k)

    if not results:
        print("No results found.")
        return results

    print(f"Query: {query}")
    print()
    for i, res in enumerate(results, 1):
        print(f"{i}. {res['title']} (score: {res['score']})")
        print(res["snippet"])
        print(res["url"])
        print()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 1 Smart Query Retrieval System demo."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Search query to rank against the local sample documents.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of ranked results to display.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    query = " ".join(args.query).strip() if args.query else input("Enter query: ").strip()

    if not query:
        raise SystemExit("Please provide a non-empty query.")

    run_query(query, top_k=max(1, args.top_k))


if __name__ == "__main__":
    main()
