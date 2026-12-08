# REQUIREMENTS CHECKLIST

Cerintele temei si unde sunt acoperite in proiect. De verificat inainte de predare.

| Cerinta | Unde | Stare |
|---------|------|-------|
| Model extractiv bazat pe BERT | `src/qa/reader.py`, `src/qa/train.py`; DistilBERT 77,6/85,6 si BERT-base 81,2/88,5 pe HF Hub | gata |
| Raspuns pe baza unui pasaj | `QAReader.answer` + demo, tab "Pasaj dat" | gata |
| Data loading | `src/qa/data.py` | gata |
| Preprocessing | `src/qa/preprocess.py` | gata |
| Model | baseline, reader (DistilBERT, BERT), retriever (TF-IDF, BM25), pipeline open-domain (`src/qa/pipeline.py`) | gata |
| Evaluation (EM, F1, Recall@k) | EM/F1 `src/qa/evaluate.py` (validat cu HF), Recall@k + MRR `src/qa/retriever.py` | gata |
| Analiza exploratorie a datelor | `notebooks/eda.ipynb`, figuri in `docs/figures/` | gata |
| NLTK folosit vizibil | Punkt sentence split, `word_tokenize`, PorterStemmer (EDA + baseline) | gata |
| spaCy folosit vizibil | NER + noun chunks (EDA + baseline) | gata |
| scikit-learn folosit vizibil | `TfidfVectorizer` in baseline si retriever, stopwords | gata |
| Hugging Face folosit vizibil | `datasets`, `transformers` (Trainer, tokenizer cu offset mapping), `evaluate`, HF Hub (modele publice) | gata |
| Comparatie baseline vs DistilBERT vs BERT | `docs/EXPERIMENTS.md`, `notebooks/results.ipynb`, figura in `docs/figures/` | gata |
| Analiza erorilor | `src/qa/error_analysis.py`, `notebooks/error_analysis.ipynb` (suprapunere modele, granite why/how, categorii automate + 50 etichetate manual, surse de eroare in pipeline), 4 figuri `errors_*.png` | gata |
| Demo | `app/app.py` (Gradio): pasaj dat (3 modele) + open-domain; capturi in `docs/figures/demo_*.png` | gata |
| Rulabil pe laptopul profesorului | `README.md` (instalare + How to run), `docs/DEPLOYMENT.md`; testat intr-un venv nou pe o copie curata | gata |
| Documentatie | `docs/NLP_QA_System_Documentation.docx` (engleza, 11 pagini), din `docs/DOCUMENTATION_NOTES.md` | gata |
| Cod scris de la zero | tot `src/qa/`, `app/` | gata |
