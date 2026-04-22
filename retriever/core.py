import re
import math
from collections import Counter, defaultdict
from typing import List, Dict, Tuple

STOPWORDS = {
    "the","is","at","which","on","and","a","an","of","to","in","for","that","this","with","as","by","are","was","were","it","from"
}

WORD_RE = re.compile(r"\w+")


def tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = WORD_RE.findall(text)
    return [t for t in tokens if t not in STOPWORDS]


def get_snippet(text: str, query_terms: List[str], max_len: int = 200) -> str:
    # choose sentence with most overlap with query terms
    sentences = re.split(r'(?<=[.!?])\s+', text)
    best = ""
    best_score = -1
    qset = set(query_terms)
    for s in sentences:
        toks = set(tokenize(s))
        score = len(qset & toks)
        if score > best_score:
            best_score = score
            best = s
    if not best:
        best = text
    best = best.strip()
    if len(best) > max_len:
        return best[: max_len - 3].rstrip() + "..."
    return best


class Retriever:
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self.N = len(docs)
        self.vocab = set()
        self.df = defaultdict(int)
        self.doc_tfs = {}
        self.idf = {}
        self.doc_vectors = {}
        self.doc_norms = {}
        self._build()

    def _build(self):
        # compute tf and df
        for d in self.docs:
            doc_id = d["id"]
            tokens = tokenize(d.get("content", "") + " " + d.get("title", ""))
            tf = Counter(tokens)
            self.doc_tfs[doc_id] = tf
            for term in set(tokens):
                self.df[term] += 1
            self.vocab.update(tokens)
        # idf
        for term, df in self.df.items():
            self.idf[term] = math.log((self.N) / (1 + df)) + 1.0
        # build doc vectors (tf-idf)
        for d in self.docs:
            doc_id = d["id"]
            tf = self.doc_tfs[doc_id]
            vec = {}
            for term, count in tf.items():
                vec[term] = (count) * self.idf.get(term, 0.0)
            norm = math.sqrt(sum(v * v for v in vec.values()))
            self.doc_vectors[doc_id] = vec
            self.doc_norms[doc_id] = norm if norm > 0 else 1.0

    def _vectorize_query(self, query: str) -> Tuple[Dict[str, float], float]:
        tokens = tokenize(query)
        tf = Counter(tokens)
        vec = {}
        for term, count in tf.items():
            vec[term] = count * self.idf.get(term, math.log(self.N + 1))
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            norm = 1.0
        return vec, norm

    def _cosine(self, vec1: Dict[str, float], norm1: float, vec2: Dict[str, float], norm2: float) -> float:
        # dot product over intersection
        if not vec1 or not vec2:
            return 0.0
        dot = 0.0
        # iterate smaller dict
        if len(vec1) < len(vec2):
            small, large = vec1, vec2
        else:
            small, large = vec2, vec1
        for k, v in small.items():
            if k in large:
                dot += v * large[k]
        return dot / (norm1 * norm2)

    def rank(self, query: str, top_k: int = 5) -> List[Dict]:
        qvec, qnorm = self._vectorize_query(query)
        results = []
        for d in self.docs:
            doc_id = d["id"]
            score = self._cosine(qvec, qnorm, self.doc_vectors[doc_id], self.doc_norms[doc_id])
            results.append({"doc": d, "score": score})
        results.sort(key=lambda x: x["score"], reverse=True)
        # attach snippet
        qterms = tokenize(query)
        out = []
        for r in results[:top_k]:
            doc = r["doc"]
            out.append({
                "title": doc.get("title"),
                "url": doc.get("url"),
                "snippet": get_snippet(doc.get("content",""), qterms),
                "score": round(r["score"], 4),
            })
        return out


def load_sample_docs(path: str) -> List[Dict]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
