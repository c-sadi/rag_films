# rag_films
# Moteur de recommandation de films

##  Description

Ce projet est une plateforme de recommandation de films basée sur une architecture **RAG (Retrieval-Augmented Generation)**.

L'utilisateur pose une question en langage naturel (ex : *"film romantique bien noté en anglais"*), et l'application retourne des recommandations pertinentes basées sur une base de données de films.

## Fonctionnement

L'application repose sur 3 étapes principales :

### 1. Indexation des données
Le script `indexation.py` :
- charge le dataset TMDb
- transforme chaque film en texte (titre, synopsis, genre, note…)
- découpe en chunks
- génère des embeddings avec Sentence Transformers
- stocke :
  - un index vectoriel avec FAISS
  - les chunks dans un fichier JSON

### 2. Recherche (Retrieval)

Dans `rag.py` :
- la question utilisateur est transformée en embedding
- FAISS récupère les chunks les plus similaires
- possibilité de filtrer par langue
- tri des résultats par note

### 3. Génération (LLM)

- les chunks sont injectés dans un prompt (`context.txt`)
- un modèle LLM (via Groq) génère la réponse
- seules les informations présentes dans les chunks sont utilisées

## Interface utilisateur

L'application utilise **Streamlit** pour fournir :
- un champ de recherche
- un filtre par langue
- des recommandations de films
- les sources utilisées (titre, note, similarité)

## Technologies utilisées

- Python
- FAISS (recherche vectorielle)
- Sentence Transformers (embeddings)
- Groq (LLM)
- Streamlit (interface)
- Pandas / NumPy
