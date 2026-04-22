import unittest

from retriever.core import Retriever, get_snippet, tokenize


SAMPLE_DOCS = [
    {
        "id": "doc1",
        "title": "Information Retrieval Basics",
        "url": "https://example.com/ir",
        "content": "Information retrieval systems preprocess user queries and rank documents.",
    },
    {
        "id": "doc2",
        "title": "TF-IDF Ranking",
        "url": "https://example.com/tfidf",
        "content": "TF-IDF is a document representation method used in search and ranking.",
    },
    {
        "id": "doc3",
        "title": "Weather Updates",
        "url": "https://example.com/weather",
        "content": "Weather forecasts describe rain, wind, and temperature changes.",
    },
]


class TokenizeTests(unittest.TestCase):
    def test_tokenize_removes_stopwords_and_lowercases(self):
        self.assertEqual(
            tokenize("This is A Smart Retrieval System"),
            ["smart", "retrieval", "system"],
        )


class SnippetTests(unittest.TestCase):
    def test_get_snippet_prefers_query_overlap(self):
        text = (
            "Weather changes across regions. "
            "TF-IDF ranking improves retrieval relevance. "
            "Sports updates arrive hourly."
        )
        snippet = get_snippet(text, ["tf", "idf", "ranking", "retrieval"])
        self.assertIn("ranking improves retrieval relevance", snippet.lower())


class RetrieverTests(unittest.TestCase):
    def test_rank_returns_most_relevant_doc_first(self):
        retriever = Retriever(SAMPLE_DOCS)
        results = retriever.rank("tf-idf ranking retrieval", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "TF-IDF Ranking")
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_rank_limits_number_of_results(self):
        retriever = Retriever(SAMPLE_DOCS)
        results = retriever.rank("retrieval", top_k=1)
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
