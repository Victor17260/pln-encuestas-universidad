import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import spacy
    nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
    # Marcar verbos/palabras genéricas frecuentes que suelen colarse en encuestas
    for palabra in ["tener", "haber", "hacer", "ser", "estar", "ir", "poder", "haber"]:
        nlp.vocab[palabra].is_stop = True
except Exception:
    nlp = None

stopwords_es = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del",
    "a", "en", "y", "o", "pero", "por", "para", "con", "sin", "que",
    "es", "son", "fue", "ser", "estar", "mi", "mis", "su", "sus", "al",
    "lo", "le", "les", "se", "me", "te", "nos", "hay", "muy", "mas", "más",
    "no", "ni", "tampoco", "poco", "poca", "pocos", "pocas", "mucho", "mucha",
    "muchos", "muchas", "nadie", "algo", "nada", "todo", "todos", "toda", "todas"
}

palabras_pos = {
    "bueno", "buena", "excelente", "rapido", "rapida", "rápido", "rápida",
    "util", "útil", "claro", "clara", "amable", "bien", "eficiente", "buenos", "buenas"
}
palabras_neg = {
    "malo", "mala", "pesimo", "pesima", "pésimo", "pésima", "lento", "lenta",
    "caido", "caído", "falla", "fallas", "error", "errores", "problema", "problemas",
    "demora", "demoran", "calor", "falta", "faltan", "malos", "malas"
}


def detectar_columnas(df):
    col_texto = next(
        (c for c in ["comentario", "opinion", "opinión", "texto", "comment"] if c in df.columns),
        df.columns[0]
    )
    col_area = next(
        (c for c in ["area", "área", "categoria", "categoría"] if c in df.columns),
        None
    )
    col_ref = next(
        (c for c in ["polaridad_referencia", "polaridad", "sentimiento", "referencia"] if c in df.columns),
        None
    )
    return col_texto, col_area, col_ref


def paso_1_exploracion(df, col_texto, col_area, col_ref):
    print("--- 1. EXPLORACION INICIAL ---")
    print("Filas y columnas:", df.shape)
    print("\nNulos:")
    print(df.isnull().sum())

    if col_area:
        print(f"\nPor {col_area}:")
        print(df[col_area].fillna("Sin área").value_counts())

    if col_ref:
        print(f"\nPor {col_ref}:")
        print(df[col_ref].fillna("Neutra").value_counts())

    textos_validos = df[col_texto].dropna().astype(str)
    prom = textos_validos.apply(lambda x: len(re.findall(r"[a-záéíóúüñA-ZÁÉÍÓÚÜÑ0-9]+", x))).mean()
    print(f"\nPromedio de palabras por comentario: {prom:.2f}")


def limpiar_texto(texto):
    if not isinstance(texto, str) or not texto.strip():
        return ""

    texto = texto.lower()
    # Quitar URLs, números y signos dejando letras con tilde y ñ
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    if not texto:
        return ""

    if nlp is not None:
        # Lematizar con spaCy sobre la frase limpia para que el contexto ayude al lema
        doc = nlp(texto)
        lemas = []
        for tok in doc:
            lema = tok.lemma_.lower().strip()
            if (
                not tok.is_stop
                and not tok.is_punct
                and not tok.is_space
                and lema != "-pron-"
                and lema not in stopwords_es
                and len(lema) > 1
            ):
                lemas.append(lema)
        return " ".join(lemas)

    # Respaldo básico si spaCy no está disponible
    palabras = [p for p in texto.split() if p not in stopwords_es and len(p) > 2]
    return " ".join([p[:-1] if len(p) > 4 and p.endswith("s") else p for p in palabras])


def paso_2_limpieza(df, col_texto):
    print("\n--- 2. LIMPIEZA Y LEMATIZACION ---")
    df = df.copy()
    df["texto_limpio"] = df[col_texto].fillna("").astype(str).apply(limpiar_texto)
    muestra = df[[col_texto, "texto_limpio"]].head(5)
    print(muestra.to_string())
    return df


def paso_3_tfidf_y_graficos(df, col_area, col_ref):
    print("\n--- 3. TF-IDF Y GRAFICOS ---")
    if col_ref:
        df_neg = df[df[col_ref].astype(str).str.strip().str.lower().str.startswith("neg")]
    else:
        df_neg = df

    corpus_neg = df_neg["texto_limpio"][df_neg["texto_limpio"].str.strip() != ""]
    if len(corpus_neg) > 0:
        vec_neg = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        X_neg = vec_neg.fit_transform(corpus_neg)
        scores_neg = np.asarray(X_neg.mean(axis=0)).ravel()
        terms_neg = vec_neg.get_feature_names_out()

        top_n = min(15, len(terms_neg))
        top_idx = scores_neg.argsort()[::-1][:top_n]
        top_terms = [terms_neg[i] for i in top_idx]
        top_scores = [scores_neg[i] for i in top_idx]

        plt.figure(figsize=(10, 6))
        plt.barh(top_terms[::-1], top_scores[::-1], color="crimson")
        plt.title("Top 15 terminos y bigramas negativos (TF-IDF)")
        plt.xlabel("Peso TF-IDF promedio")
        plt.ylabel("Termino / Bigrama")
        plt.tight_layout()
        plt.savefig("top15_negativos.png", dpi=300, bbox_inches="tight")
        plt.close()

    if col_area:
        areas = df[col_area].dropna().astype(str).unique()
        n_areas = len(areas)
        fig, axes = plt.subplots(nrows=n_areas, ncols=1, figsize=(10, max(4, 3.2 * n_areas)))
        if n_areas == 1:
            axes = [axes]

        for ax, area in zip(axes, areas):
            sub = df[df[col_area].astype(str) == area]["texto_limpio"]
            palabras = [p for txt in sub for p in txt.split() if len(p) > 2 and p not in stopwords_es]
            freq = pd.Series(palabras).value_counts().head(6).sort_values()
            if len(freq) > 0:
                freq.plot(kind="barh", ax=ax, color="steelblue")
            ax.set_title(f"Area: {area}")
            ax.set_xlabel("Frecuencia")

        plt.tight_layout(pad=1.5)
        plt.savefig("terminos_por_area.png", dpi=300, bbox_inches="tight")
        plt.close()

    print("Graficos guardados: top15_negativos.png y terminos_por_area.png")


def sentimiento_simple(texto):
    if not isinstance(texto, str):
        return "Neutra"
    palabras = re.findall(r"[a-záéíóúüñ]+", texto.lower())
    score = 0
    for i, p in enumerate(palabras):
        negada = (
            (i > 0 and palabras[i - 1] in {"no", "ni", "sin", "tampoco"})
            or (i > 1 and palabras[i - 2] in {"no", "ni", "sin", "tampoco"})
        )
        if p in palabras_pos:
            score += -1 if negada else 1
        elif p in palabras_neg:
            score += 1 if negada else -1

    if score > 0:
        return "Positiva"
    if score < 0:
        return "Negativa"
    return "Neutra"


def paso_4_sentimiento(df, col_texto, col_area, col_ref):
    print("\n--- 4. ANALISIS DE SENTIMIENTO ---")
    df = df.copy()
    df["polaridad_calc"] = df[col_texto].fillna("").astype(str).apply(sentimiento_simple)
    print(df["polaridad_calc"].value_counts())

    if col_ref:
        ref_norm = df[col_ref].fillna("Neutra").astype(str).str.strip().str.capitalize()
        coinciden = (df["polaridad_calc"] == ref_norm).mean() * 100
        print(f"Porcentaje de coincidencia: {coinciden:.2f}%")

        errores = df[df["polaridad_calc"] != ref_norm]
        print(f"Total de errores: {len(errores)}")
        for idx, row in errores.iterrows():
            area_val = row[col_area] if col_area else "N/A"
            print(
                f"[Index {idx}] Area: {area_val} | Ref: {row[col_ref]} | "
                f"Calc: {row['polaridad_calc']} | Texto: {row[col_texto]}"
            )
    return df


def main():
    df = pd.read_csv("dataset_opiniones.csv")
    col_texto, col_area, col_ref = detectar_columnas(df)
    paso_1_exploracion(df, col_texto, col_area, col_ref)
    df = paso_2_limpieza(df, col_texto)
    paso_3_tfidf_y_graficos(df, col_area, col_ref)
    paso_4_sentimiento(df, col_texto, col_area, col_ref)


if __name__ == "__main__":
    main()