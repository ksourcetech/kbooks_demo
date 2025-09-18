# kbooks_semantic_mapper.py
# Semantic Mapper with unified embedding backend (HuggingFace or OpenAI) + cache

import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import os, json, ast

CACHE_FILE = "embedding_cache.json"

# --- Flattening helper --- #
def flatten_dict(d, parent_key=""):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items


# --- Embedding Provider --- #
class EmbeddingProvider:
    def __init__(self, backend="huggingface", cache_file=CACHE_FILE):
        """
        backend: "huggingface" or "openai"
        """
        self.backend = backend
        self.cache_file = cache_file

        # Load cache if available
        if os.path.exists(cache_file):
            with open(cache_file, "r") as f:
                self.cache = json.load(f)
        else:
            self.cache = {}

        # Initialize backend
        if backend == "huggingface":
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        elif backend == "openai":
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            raise ValueError("Invalid backend. Use 'huggingface' or 'openai'.")

    def get_embedding(self, text: str):
        text = text.strip().lower()

        # Return from cache if exists
        if text in self.cache:
            return np.array(self.cache[text], dtype="float32")

        # Otherwise compute embedding
        if self.backend == "huggingface":
            emb = self.model.encode(text, normalize_embeddings=True)
        elif self.backend == "openai":
            response = self.client.embeddings.create(
                model="text-embedding-3-large",
                input=text
            )
            emb = np.array(response.data[0].embedding, dtype="float32")

        # Save to cache
        self.cache[text] = emb.tolist()
        self._save_cache()

        return emb

    def _save_cache(self):
        with open(self.cache_file, "w") as f:
            json.dump(self.cache, f)


# --- Class for semantic mapping --- #

INDEX_FILE = "chapter1.index"
KEYS_FILE = "keys.json"
EMB_FILE = "embeddings.npy"


class SemanticMapper:
    
    def __init__(self, stored_data: dict, backend="huggingface"):
        self.stored_data = stored_data
        self.flat_data = flatten_dict(stored_data)
        self.keys = list(self.flat_data.keys())
        self.emb_provider = EmbeddingProvider(backend=backend)

        if os.path.exists(INDEX_FILE) and os.path.exists(KEYS_FILE) and os.path.exists(EMB_FILE):
            # --- Load everything ---
            self.index = faiss.read_index(INDEX_FILE)
            with open(KEYS_FILE, "r") as f:
                self.keys = json.load(f)
            self.embeddings = np.load(EMB_FILE)
        else:
            # --- Build embeddings only once ---
            self.embeddings = np.array(
                [self.emb_provider.get_embedding(k) for k in self.keys]
            )
            faiss.normalize_L2(self.embeddings)

            # Build FAISS index
            self.index = self._build_index(self.embeddings)

            # Save everything
            faiss.write_index(self.index, INDEX_FILE)
            with open(KEYS_FILE, "w") as f:
                json.dump(self.keys, f)
            np.save(EMB_FILE, self.embeddings)


    
    def _build_index(self, embeddings):
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        return index

    def search(self, query: str, threshold: float = 0.5):
        query_clean = query.replace("_", " ").strip().lower()
        q_embed = self.emb_provider.get_embedding(query_clean).reshape(1, -1)
        faiss.normalize_L2(q_embed)

        scores, indices = self.index.search(q_embed, k=1)
        score = scores[0][0]
        best_idx = indices[0][0]
        matched_key = self.keys[best_idx]
        matched_value = self.flat_data[matched_key]

        if score >= threshold:
            return matched_key, matched_value, float(score)
        else:
            return None, "No confident match found", float(score)


# --- Usage wrapper for kBooks GUI --- #
def get_semantic_answer(stored_data: dict, question: str, backend="huggingface") -> str:
    try:
        mapper = SemanticMapper(stored_data, backend=backend)
        _, answer, _ = mapper.search(question)
        return answer
    except Exception as e:
        return f"Error: {str(e)}"


def get_semantic_answer_new(stored_data, question: str, backend="huggingface") -> str:
    """
    Flexible version:
    - If stored_data is already a dict, use it directly.
    - If it's a JSON string, parse with json.loads.
    - If it's a Python dict string, parse with ast.literal_eval.
    """
    try:
        if isinstance(stored_data, str):
            try:
                stored_data = json.loads(stored_data)   # JSON format
            except json.JSONDecodeError:
                stored_data = ast.literal_eval(stored_data)  # Python dict string

        mapper = SemanticMapper(stored_data, backend=backend)
        _, answer, _ = mapper.search(question)
        return answer if answer else "No answer found."
    except Exception as e:
        return f"Error: {str(e)}"



################

# --- Example interactive usage --- #
if __name__ == "__main__":
    Premise1 = "All dogs are cats"
    Premise2 = "No cats are goats"
    s1, p1, s2, p2, mt = 'dogs', 'cats', 'cats', 'goats', 'cats'
    type1,type2 = 'A','E'

    conclusion = 'No dogs are goats'
    converse_of_c = 'No goats are dogs'
    converse_of_p1 = 'Some cats are dogs'
    converse_of_p2 = 'No goats are cats'

    implecation_of_c = 'No dogs are goats'
    implecation_of_p1 = 'Some dogs are cats'
    implecation_of_p2 = 'No cats are goats'

    
    stored_data = {
        'conclusion':conclusion,
        
        "converse_of_conclusion": converse_of_c,
        "converse_of_premise1": converse_of_p1,
        "converse_of_premise2": converse_of_p2,

        'implecation_of_conclusion': implecation_of_c,
        'implecation_of_premise1': implecation_of_p1,
        'implecation_of_premise2': implecation_of_p2,
        
        "implication_of_conclusion": "If all dogs are cats and all cats are goats, then All dogs are goats.",

        "terms": {"predicate": p2, "middle term": mt, "subject": s1, "common term": mt},
        "term_distributions": {p2: "not distributed", mt: "yes, distributed", s1: "yes, distributed", "middle term": "yes distributed"},

        "Premise 1": Premise1,
        "Premise 2": Premise2,

        "premise_type": {"premise1": type1, "premise2": type2},

        "Middle Term Cats": "distributed in premise 2",
        "middle term distribution": "distributed in the second premise",

        'what do you mean by middle term': 'the term that appears in both the terms',
        'what do you mean by common term': 'the term that appears in both the terms',
    }





answer = get_semantic_answer(stored_data, "what is middle term?", backend="huggingface")
print(answer)

answer = get_semantic_answer(stored_data, "what is common term?", backend="huggingface")
print(answer)









