import streamlit as st
import pandas as pd
from transformers import pipeline
from pathlib import Path

MODELO = "cardiffnlp/twitter-roberta-base-sentiment"
ROTULOS = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}
NOMES = {"negative": "Negativo", "neutral": "Neutro", "positive": "Positivo"}
RAIZ = Path(__file__).parent
TITULOS = {
    "12-angry-men": "12 Angry Men",
    "everything-everywhere-all-at-once": "Everything Everywhere All at Once",
    "solaris": "Solaris",
    "the-empire-strikes-back": "The Empire Strikes Back",
    "war-and-peace": "War and Peace",
}
ASPECTOS_PT = {
    "plot": "Roteiro", "cinematography": "Fotografia", "acting": "Atuação",
    "direction": "Direção", "soundtrack": "Trilha sonora", "characters": "Personagens",
}

@st.cache_resource(show_spinner="Carregando o modelo (só na primeira vez)...")
def carregar_modelo():
    return pipeline("sentiment-analysis", model=MODELO, top_k=None)

@st.cache_data
def carregar_dados():
    resumo = pd.read_csv(RAIZ / "data/processed/resumo_filmes.csv", index_col=0)
    contagem = pd.read_csv(RAIZ / "data/processed/contagem_aspectos.csv", index_col=0)
    return resumo, contagem

def classificar(texto):
    modelo = carregar_modelo()
    saida = modelo([texto], truncation=True, max_length=256)[0]
    return {ROTULOS[p["label"]]: p["score"] for p in saida}

st.set_page_config(page_title="Beyond the Stars", page_icon="🎬", layout="wide")
st.title("🎬 Beyond the Stars")
st.caption("As notas em estrelas representam o que as pessoas sentem sobre um filme?")
aba_review, aba_filmes = st.tabs(["Review Explorer", "Comparar filmes"])

with aba_review:
    st.subheader("Analise uma review")
    texto = st.text_area("Cole uma review (em inglês):", height=150)
    st.caption('Teste, por exemplo: "The cinematography was absolutely beautiful." '
               'ou "this movie is terrible, I hated every minute of it".')

    if st.button("Analisar"):
        if len(texto.split()) < 3:
            st.warning("Escreva pelo menos 3 palavras.")
        else:
            with st.spinner("Analisando..."):
                probs = classificar(texto)

            vencedor = max(probs, key=probs.get)
            col1, col2 = st.columns(2)
            col1.metric("Sentimento", NOMES[vencedor])
            col1.caption(f"Confiança do modelo: {probs[vencedor]:.0%}")

            grafico = pd.DataFrame(probs.items(), columns=["Sentimento", "Probabilidade"])
            grafico["Sentimento"] = grafico["Sentimento"].map(NOMES)
            col2.bar_chart(grafico, x="Sentimento", y="Probabilidade")

            if len(texto.split()) > 190:
                st.warning("Review longa: o modelo lê só os primeiros 256 tokens (começo do texto).")

            st.caption("O modelo mede o tom do texto e pode errar com ironia, piada ou temas pesados.")


with aba_filmes:
    st.subheader("Compare filmes: estrelas, sentimento e aspectos")
    resumo, contagem = carregar_dados()

    escolhidos = st.multiselect(
        "Escolha os filmes:",
        options=list(resumo.index),
        default=["12-angry-men", "war-and-peace"],
        format_func=lambda f: TITULOS.get(f, f),
    )

    if not escolhidos:
        st.info("Escolha pelo menos um filme.")
    else:
        colunas = {"media": "Média ★", "desvio": "Desvio ★", "roberta_negative": "Negativo",
                   "roberta_neutral": "Neutro", "roberta_positive": "Positivo",
                   "plot_critica": "Críticas ao roteiro"}
        tabela = resumo.loc[escolhidos, list(colunas)].rename(index=TITULOS, columns=colunas)

        st.markdown("**Estrelas e sentimento do texto (RoBERTa)**")
        formatos = {c: "{:.0%}" for c in ["Negativo", "Neutro", "Positivo", "Críticas ao roteiro"]}
        formatos.update({"Média ★": "{:.2f}", "Desvio ★": "{:.2f}"})
        st.dataframe(tabela.style.format(formatos))
        st.bar_chart(tabela[["Negativo", "Neutro", "Positivo"]],
                     color=["#d9534f", "#bbbbbb", "#5cb85c"])

        # 2) nota por aspecto 
        notas = resumo.filter(like="nota_")
        notas.columns = [c.replace("nota_", "") for c in notas.columns]
        notas = notas.T.where(contagem >= 10)
        notas = notas[escolhidos].rename(index=ASPECTOS_PT, columns=TITULOS)

        st.markdown("**Nota por aspecto** (de -1, só críticas, a +1, só elogios)")
        st.dataframe(notas.style.format("{:.2f}", na_rep="—"))
        st.caption("— (None) = menos de 10 menções: dado insuficiente. Opiniões lidas por um LLM "
                   "(gemini-3.5-flash-lite) em 190 reviews por filme.")

        st.image(str(RAIZ / "reports/figures/heatmap_aspectos.png"), width=700,
                 caption="Todos os filmes (células em branco: menos de 10 menções)")