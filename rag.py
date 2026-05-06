import json
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
from config import (
    MODEL_EMBEDDING_NAME,
    MODEL_LLM_NAME,
    FAISS_INDEX_PATH,
    CHUNKS_PATH,
    CONTEXT_PATH,
    TOP_K,
    SEUIL_PERTINENCE
)

load_dotenv()


class RAG:

    def __init__(self):
        self.index = None
        self.all_chunks = []
        self.model = None
        self.client = None
        self.prompt_system = None

    def load_index(self):
        if not os.path.exists(FAISS_INDEX_PATH):
            raise FileNotFoundError("Index FAISS introuvable")

        if not os.path.exists(CHUNKS_PATH):
            raise FileNotFoundError("Chunks introuvables")

        self.index = faiss.read_index(FAISS_INDEX_PATH)

        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            self.all_chunks = json.load(f)

        return self


    def load_model(self):
        self.model = SentenceTransformer(MODEL_EMBEDDING_NAME)
        return self

  
    def load_client(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY manquante")

        self.client = Groq(api_key=api_key)
        return self


    def load_prompt(self):
        if not os.path.exists(CONTEXT_PATH):
            raise FileNotFoundError("context.txt introuvable")

        with open(CONTEXT_PATH, "r", encoding="utf-8") as f:
            self.prompt_system = f.read()

        return self

    
    def initialize(self):
        return (
            self.load_index()
            .load_model()
            .load_client()
            .load_prompt()
        )


    def search(self, question: str, k: int = TOP_K, langue: str = None):

        vecteur = self.model.encode([question]).astype("float32")

        distances, indices = self.index.search(vecteur, k=20)

        results = []

        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.all_chunks[idx]

            if langue and chunk["metadata"]["langue"] != langue:
                continue

            results.append({
                "contenu": chunk["contenu"],
                "metadata": chunk["metadata"],
                "score": float(dist)
            })

            if len(results) == k:
                break

        # tri par score (meilleurs d'abord)
        results = sorted(results, key=lambda x: x["score"])

        return results


    def build_context(self, results):

        context = ""

        for i, r in enumerate(results):
            context += f"""
Film : {r['metadata']['titre']} ({r['metadata']['annee']})
Note : {r['metadata']['note']}/10
Langue : {r['metadata']['langue']}

Description :
{r['contenu']}

"""

        return context


    def generate_answer(self, question, results):

        meilleur_score = results[0]["score"] if results else 999
        est_pertinent = meilleur_score <= SEUIL_PERTINENCE

        contexte = self.build_context(results)
        prompt = self.prompt_system.replace("{{chunks}}", contexte)

        response = self.client.chat.completions.create(
            model=MODEL_LLM_NAME,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": question}
            ]
        )

        return {
            "reponse": response.choices[0].message.content,
            "est_pertinent": est_pertinent,
            "meilleur_score": meilleur_score
        }

    def interoge(self, question: str, langue: str = None):

        results = self.search(question, langue=langue)
        output = self.generate_answer(question, results)

        return {
            "reponse": output["reponse"],
            "est_pertinent": output["est_pertinent"],
            "meilleur_score": output["meilleur_score"],
            "sources": [
                {
                    "titre": r["metadata"]["titre"],
                    "note": r["metadata"]["note"],
                    "annee": r["metadata"]["annee"],
                    "langue": r["metadata"]["langue"],
                    "score": r["score"]
                }
                for r in results
            ]
        }