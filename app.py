import streamlit as st
from rag import RAG

# ===============================
# CONFIG PAGE
# ===============================
st.set_page_config(
    page_title="🎬 RAG Films",
    page_icon="🎬",
    layout="centered"
)

# ===============================
# STYLE CSS
# ===============================
st.markdown("""
<style>
.source-box {
    font-size:14px;
    padding:10px;
    border-radius:10px;
    background-color:#f5f5f5;
    margin-bottom:10px;
}
.response-text {
    font-size:16px;
    line-height:1.6;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# TITRE
# ===============================
st.title("🎬 Recommandation de films (RAG)")
st.write("Pose ta question pour obtenir des recommandations de films 🎥")

# ===============================
# LOAD RAG (CACHE)
# ===============================
@st.cache_resource
def load_rag():
    rag = RAG()
    rag.initialize()
    return rag

rag = load_rag()

# ===============================
# INPUT UTILISATEUR
# ===============================
question = st.text_input(
    "💬 Ta question :",
    placeholder="Ex: film romantique en anglais bien noté"
)

langue = st.selectbox(
    "🌍 Filtrer par langue (optionnel)",
    ["Toutes", "en", "fr", "es", "it"]
)

# ===============================
# BOUTON RECHERCHE
# ===============================
if st.button("🔍 Rechercher"):

    if not question:
        st.warning("⚠️ Pose une question")
    else:
        with st.spinner("Recherche en cours..."):

            langue_filtre = None if langue == "Toutes" else langue
            resultat = rag.interoge(question, langue=langue_filtre)

        # ===============================
        # PERTINENCE
        # ===============================
        if not resultat["est_pertinent"]:
            st.warning("⚠️ Résultats peu pertinents")

        # ===============================
        # RECOMMANDATIONS
        # ===============================
        st.subheader("🎯 Recommandations")

        reponses = resultat["reponse"].split("\n")

        for r in reponses:
            if r.strip():
                st.markdown(
                    f"<div class='response-text'>{r}</div>",
                    unsafe_allow_html=True
                )

        # ===============================
        # SOURCES
        # ===============================
        st.subheader("📚 Sources utilisées")

        for i, s in enumerate(resultat["sources"]):
            score = s["score"]

            if score < 4.0:
                couleur = "🟢"
            elif score < 6.0:
                couleur = "🟡"
            else:
                couleur = "🔴"

            st.markdown(f"""
<div class="source-box">
<b>{i+1}. {s['titre']} ({s['annee']})</b><br>
Note: {s['note']}/10<br>
Similarité: {score:.2f} {couleur}
</div>
""", unsafe_allow_html=True)