# 🎬 Beyond the Stars

**Análise de reviews de filmes com NLP e LLM: as notas em estrelas realmente representam o que as pessoas sentem?**

🔗 **[App ao vivo](https://beyond-the-stars-project.streamlit.app/)** · 📓 **[Notebook de conclusões](notebooks/11_conclusoes.ipynb)**

> O app hiberna depois de 12 horas sem acesso. Na primeira visita ele pode levar um tempo para acordar e carregar o modelo.

## Resumo

Este projeto analisa reviews do Letterboxd para investigar se a nota em estrelas reflete o que a pessoa escreveu. Combina um modelo de sentimento (RoBERTa) com um LLM (Gemini) que lê **cada aspecto do filme** (roteiro, fotografia, atuação, direção, trilha e personagens) e o **vínculo pessoal** da pessoa com o filme. O LLM foi validado contra um gabarito manual de 50 reviews.

**Resposta curta:** em geral, sim: o texto acompanha a nota. Mas a estrela é um resumo grosseiro. As estrelas não capturam toda a complexidade das opiniões, e fatores como ironia, subjetividade e contexto pessoal podem fazer com que os modelos de IA interpretem uma review de forma diferente da intenção do autor.

## Principais resultados

1. **Estrelas e texto andam juntos.** A fração de reviews negativas cai de 80% (0,5★) para 16% (5★). O sentimento médio passa de negativo para positivo entre 3,0★ e 3,5★ e **praticamente não muda entre 4,5★ e 5,0★**.
2. **O RoBERTa nem sempre entende a opinião sobre o filme.** O *12 Angry Men* tem a maior nota média do conjunto (4,80★), mas o RoBERTa classificou 23% das suas reviews como negativas, e **94,9% dessas têm 4★ ou mais**. Isso acontece porque o modelo pode confundir temas negativos, como julgamento, assassinato e preconceito, com uma opinião negativa sobre o filme.
3. **Os aspectos explicam o que a estrela esconde.** *Everything Everywhere* (3,98★) é dividido pelo roteiro e pela direção; *War and Peace* (3,10★) é criticado em roteiro, personagens e direção ao mesmo tempo. O roteiro é o aspecto mais criticado (47% das menções negativas), mas **56% dessas críticas vêm de um só filme**; sem o *War and Peace*, roteiro, direção e personagens têm frequências de crítica parecidas (13%, 11% e 10%).
4. **As opiniões sobre os aspectos acompanham as notas.** Em roteiro, direção e personagens, quem critica dá, em média, de 2,2 a 2,6 estrelas. Já quem elogia dá cerca de 4,7 estrelas.
5. **Vínculo pessoal.** Aparece em 34% das reviews de 5★. Entre as de 5★, *Empire Strikes Back* e *Solaris* (41%) ficam acima do *12 Angry Men* (23%).

**1. Distribuição de sentimento por nota em estrelas**
![Sentimento por nota](reports/figures/heatmap_nota_sentimento.png)

**2. Sentimento médio do texto por avaliação em estrelas**
![Sentimento médio por nota](reports/figures/score_medio_nota.png)

**3. Distribuição de sentimento por aspecto cinematográfico e filme**
![Nota por aspecto e filme](reports/figures/heatmap_aspectos.png)

## O app

| Review Explorer | Comparar filmes |
| --- | --- |
| Cole uma review e veja o sentimento e as probabilidades (RoBERTa, ao vivo) | Escolha filmes e compare estrelas, sentimento do texto e nota por aspecto |
| ![Review Explorer](reports/figures/app_review_explorer.png) | ![Comparar filmes](reports/figures/app_comparar_filmes.png) |

A classificação de sentimento é realizada em tempo real pelo RoBERTa. A análise de aspectos utiliza resultados previamente processados pelo Gemini, sem chamadas à API durante a utilização do aplicativo.

## Como funciona

| Etapa | O que foi feito |
| --- | --- |
| Dados | 90.016 reviews dos 250 filmes mais bem avaliados do Letterboxd ([Kaggle](https://www.kaggle.com/datasets/riyosha/letterboxd-movie-reviews-90000)); 86.513 com nota |
| Amostra | Até 1.000 reviews por nota (7.473 no total), porque 5★ domina o dataset |
| Sentimento | RoBERTa `cardiffnlp/twitter-roberta-base-sentiment` (negativo, neutro, positivo) |
| 5 filmes | *12 Angry Men*, *Empire Strikes Back*, *Everything Everywhere All at Once*, *Solaris* e *War and Peace*, escolhidos por média e desvio das estrelas. 1.645 reviews |
| Aspectos e vínculo | `gemini-3.5-flash-lite` em 950 reviews (190 por filme). O prompt está em [`prompts/aspect_sentiment_v1.txt`](prompts/aspect_sentiment_v1.txt) |
| Validação | Gabarito manual de 50 reviews ([`data/processed/gabarito.csv`](data/processed/gabarito.csv)) |

### Validação do LLM

A qualidade das classificações do Gemini foi avaliada por meio de um gabarito manual de 50 reviews, totalizando 350 células de avaliação (50 reviews × 7 campos).

O modelo alcançou **90,6% de concordância** com as anotações humanas, contra 71% de uma IA que respondesse "não mencionado" para tudo.

A maior parte das divergências ocorreu na identificação de menções: o modelo identificou aspectos que não foram reconhecidos pelo anotador humano com mais frequência do que deixou de identificar aspectos mencionados.

| Métrica | Resultado |
| --- | ---: |
| Reviews avaliadas | 50 |
| Células avaliadas | 350 |
| Concordância | 90,6% |
| IA "não mencionado" | 71% |
| Falsos positivos de menção | 18 |
| Falsos negativos de menção | 12 |
| Divergências de sentimento | 3 |

## Limitações

1. **Escopo da análise:** os resultados descrevem apenas cinco filmes selecionados por contraste nas avaliações, e não o Letterboxd inteiro.
2. **Viés de seleção:** os dados vêm dos 250 filmes mais bem avaliados da plataforma, com predominância de avaliações de 5 estrelas.
3. **Limitações do RoBERTa:** O RoBERTa mede o tom, não a opinião: assim erra com ironia, humor e temas sombrios. Além disso, lê somente os primeiros 256 tokens de cada review.
4. **Validação pequena:** 50 reviews e um único anotador.
5. **Frequência de menções:** células com menos de 10 menções foram omitidas das análises. Além disso, a frequência da menção de um aspecto não representa sua importância.

## Estrutura

```
├── app.py                 # app Streamlit
├── requirements.txt       # dependências do app
├── notebooks/             # análise, na ordem 01 a 11
├── prompts/               # prompt do LLM (versionado)
├── data/processed/        # só resultados agregados e o gabarito
└── reports/figures/       # figuras usadas no README e no app
```

## Como reproduzir

Os dados com o texto das reviews **não estão no repositório**.

1. Baixe o dataset do [Kaggle](https://www.kaggle.com/datasets/riyosha/letterboxd-movie-reviews-90000) e coloque o CSV em `data/raw/`.
2. Crie o ambiente (Python 3.13) e instale as dependências:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   pip install jupyter matplotlib seaborn scikit-learn tqdm python-dotenv google-genai
   ```
3. Para os notebooks 07 e 09, crie um arquivo `.env` com `GEMINI_API_KEY=sua_chave` (modelo utilizado: `gemini-3.5-flash-lite`).
4. Rode os notebooks na ordem. Os resultados agregados já estão em `data/processed/`, então o app e o notebook 11 funcionam sem refazer tudo.
5. Para rodar o app localmente:
   ```bash
   streamlit run app.py
   ```

## Tecnologias

Python · pandas · Hugging Face Transformers (RoBERTa) · PyTorch · Google Gemini API · scikit-learn · matplotlib · seaborn · Jupyter Notebook · Streamlit
