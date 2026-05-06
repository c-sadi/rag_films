import pandas as pd
import ast
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config import (
    MODEL_EMBEDDING_NAME,
    FAISS_INDEX_PATH,
    CHUNKS_PATH,
    DATA_PATH,
    CHUNK_TAILLE_MAX,
    CHUNK_OVERLAP,
    BATCH_SIZE
)

class Indexer:
    def __init__(self):
        self.df = None
        self.all_chunks = []
        self.model = None
        self.index = None
    
# Charge le CSV TMDb depuis le chemin défini dans config.py
    def load_csv(self):
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(f"CSV introuvable : {DATA_PATH}")
        
        self.df = pd.read_csv(DATA_PATH)
        return self

# Extrait les noms depuis une colonne JSON comme genres ou keywords
    @staticmethod
    def parse_names(field):
        try:
            items = ast.literal_eval(field)
            return ", ".join([x["name"] for x in items])
        except:
            return ""

#Convertit une ligne du CSV en texte riche pour l'embedding
    @staticmethod
    def row_to_text(row):
        parts = []

        if pd.notna(row.get("title")):
            parts.append(f"Titre: {row['title']}")

        if pd.notna(row.get("overview")) and row["overview"]:
            parts.append(f"Synopsis: {row['overview']}")

        genres = Indexer.parse_names(row.get("genres", "[]"))
        if genres:
            parts.append(f"Genres: {genres}")

        if pd.notna(row.get("release_date")):
            parts.append(f"Année: {str(row['release_date'])[:4]}")

        if pd.notna(row.get("vote_average")):
            parts.append(f"Note: {row['vote_average']}/10")

        if pd.notna(row.get("runtime")):
            parts.append(f"Durée: {int(row['runtime'])} min")

        if pd.notna(row.get("original_language")):
            parts.append(f"Langue: {row['original_language']}")

        return " ".join(parts)

#Découpe un texte long en chunks avec overlap
    @staticmethod
    def chunker(texte: str) -> list:
        if len(texte) <= CHUNK_TAILLE_MAX:
            return [texte]

        chunks = []
        debut = 0
        while debut < len(texte):
            fin = debut + CHUNK_TAILLE_MAX
            chunks.append(texte[debut:fin])
            debut += CHUNK_TAILLE_MAX - CHUNK_OVERLAP

        return chunks

#Assemble tous les chunks avec leurs métadonnées
    def prepare_documents(self):
        if self.df is None:
            raise RuntimeError("CSV non chargé !")

        self.df["text"] = self.df.apply(self.row_to_text, axis=1)

        for i, row in self.df.iterrows():
            morceaux = self.chunker(row["text"])
            for j, morceau in enumerate(morceaux):
                self.all_chunks.append({
                    "id": f"film_{i}_chunk_{j}",
                    "contenu": morceau,
                    "metadata": {
                        "titre": str(row["title"]),
                        "note": float(row["vote_average"]) if pd.notna(row["vote_average"]) else 0.0,
                        "annee": str(row["release_date"])[:4] if pd.notna(row["release_date"]) else "",
                        "langue": str(row["original_language"]) if pd.notna(row["original_language"]) else ""
                    }
                })
        return self

#Charge le modèle d'embedding défini dans config.py
    def load_model(self):
        self.model = SentenceTransformer(MODEL_EMBEDDING_NAME)
        return self

# Transforme les chunks en vecteurs
    def create_embeddings(self):
        if not self.all_chunks:
            raise RuntimeError("Aucun chunk disponible !")

        chunks = [chunk["contenu"] for chunk in self.tous_les_chunks]

        embeddings = self.model.encode(
            chunks,
            show_progress_bar=True,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True
        )
        return np.array(embeddings).astype("float32")

# Vérifie si l'index FAISS + chunks sont existants sinon les créer et sauvegarder 
    def exist_index(self):
        return os.path.exists(FAISS_INDEX_PATH) and os.path.exists(CHUNKS_PATH)

    def save_index(self, embeddings):
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

        faiss.write_index(self.index, FAISS_INDEX_PATH)

        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.all_chunks, f, ensure_ascii=False, indent=2)

    def lancer(self):
        if self.exist_index():
            return self

        self \
            .load_csv_csv() \
            .load_model() \
            .prepare_documents()

        embeddings = self.creer_embeddings()
        self.save_index(embeddings)
        return self

if __name__ == "__main__":
    Indexer().lancer()