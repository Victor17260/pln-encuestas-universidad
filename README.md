# Análisis de Opiniones Estudiantiles con PLN

Procesamiento de Lenguaje Natural sobre `dataset_opiniones.csv` sin entrenamiento de modelos predictivos complejos: exploración inicial, limpieza y lematización en español con `spaCy`, extracción de términos/bigramas con TF-IDF (`ngram_range=(1,2)`) y análisis de sentimiento basado en reglas/léxico comparado contra `polaridad_referencia`.

**Integrantes:** José Pérez y Víctor Pernía

## Ejecución rápida (GitHub Codespaces o local)

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_sm
python analisis_nlp.py
