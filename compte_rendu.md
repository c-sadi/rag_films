# Compte rendu - TP RAG Recommandation de films 
# Difficultés rencontrées et décisions de conception :

Dans le cadre de ce TP j’ai fait le choix de travailler sur la construction d’un système de recommandation de films. L'utilisateur pose une question en langage naturel, le système cherche les films les plus pertinents dans une base vectorielle et un LLM génère une réponse (les recommandations). 

Conversion du CSV en texte : La première difficulté était de convertir le dataset sous format csv dont deux colonnes sous format json (liste de chaine de caractères) en un texte complet, pour cela j’ai opté pour ast.literal_eval() pour extraire les noms des genres depuis le json pour la parser et l’inclure dans le texte final. Et il fallait décider quelles colonnes prendre pour maximiser la pertinence sémantique.

Création de la base vectorielle avec FAISS : La deuxième difficulté était de créer la base de données vectorielle avec FAISS, comme on a vu en cours que ChromaDb qui est très différente de FAISS, il fallait comprendre qu’elle stocke que des vecteurs numériques qu’on gère manuellement et qu’on doit indexer (index.faiss), donc j’ai découpé (chunké) les textes en chunks qu’on a transformé en des vecteurs avec la matrice d’embedding et on a stocké ses derniers dans un fichier json l(chunks.json).

Idempotence du pipeline d'indexation : La troisième difficulté était l'encodage d’environ 6000 chunks qui prends à peu près 15min ce qui est très lent pour le lancement de chaque requête, donc j’ai implémenté une méthode pour vérifier si l’index et le json sont bien existants et il sort directement sans rien recalculer, sinon il lance le pipeline et sauvegarde les fichiers de son côté.

Architecture du code : La quatrième difficulté ou disant amélioration et apprentissage, était d’avoir une bonne architecture de code lisible et maintenable, donc j’ai créé deux classes Indexer et Rag, qui permets de séparer clairement entre la phase de conversion de données, l'indexation, le chunk et l’embedding, et la phase d'interrogation question et réponse du LLM.



