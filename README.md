# Análisis de Opiniones Estudiantiles con PLN

Procesamiento de Lenguaje Natural sobre `dataset_opiniones.csv` sin entrenamiento de modelos predictivos complejos: exploración, limpieza y lematización en español, extracción de palabras clave con TF-IDF (`ngram_range=(1,2)`) y análisis de sentimiento basado en reglas/léxico.

## Ejecución rápida (GitHub Codespaces o local)

```bash
pip install -r requirements.txt
python analisis_nlp.py