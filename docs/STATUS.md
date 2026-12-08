# STATUS

Ultima actualizare: 2026-12-08

## Faza curenta
Faza 8 — finalizare. Aplicatia e gata (demo in engleza, requirements curatat, README in engleza, test de instalare curata). Urmeaza: documentatia finala (engleza, scurta), apoi pregatirea prezentarii.

## Gata
- Setup, docs, `data.py`, `eda.ipynb` (7 figuri), `preprocess.py`, `evaluate.py` (EM/F1 identic cu HF)
- `baseline.py` (+ `build_baseline` folosit de demo): validation EM 18.98 / F1 24.68
- `reader.py` (`QAReader.answer` / `answer_many`) + `train.py` + `notebooks/train_colab.ipynb`
- Modele pe HF Hub (publice): `dariurs/distilbert-base-uncased-squad` EM 77.61 / F1 85.55; `dariurs/bert-base-uncased-squad` EM 81.22 / F1 88.54
- `retriever.py`: BM25 R@1 75.05 / R@5 91.37 / R@20 96.52; TF-IDF R@1 72.07 / R@5 89.91
- `pipeline.py`: `OpenDomainQA`; 500 intrebari, DistilBERT: EM/F1 57.2/65.8 (k=1), 62.8/69.8 (k=10), paragraf corect 74.6/83.6
- `notebooks/results.ipynb`: reader, retriever, pipeline + 3 figuri `results_*.png`
- `app/app.py`: `python -m app.app`, tab "Given passage" + tab "Open-domain" (interfata in engleza, raspuns evidentiat cu HTML)
- `README.md` (engleza), `requirements.txt` (pachete directe) + `requirements-lock.txt` (freeze complet)
- `error_analysis.py` + `notebooks/error_analysis.ipynb` + 4 figuri `errors_*.png`: 59% din greselile BERT sunt de granita; esantion manual 50 -> 46% acceptabile; in pipeline 63% din erori vin din reader, 16% din retriever

## In lucru
- Utilizatorul: verifica etichetele manuale din `results/error_analysis/errors_bert_sample_labels.csv`
- Utilizatorul: reface capturile demo (interfata e acum in engleza)

## Urmatorii pasi (de propus planul si de confirmat inainte de implementare)
1. Documentatia finala in engleza, scurta: accent pe dataset/EDA, antrenare, rezultate, grafice, analiza erorilor; demo pe scurt la final. Format de confirmat (Word / PDF).
2. Pregatirea prezentarii: parcurgem tot proiectul pas cu pas (termeni, antrenare, date, erori), apoi un speech. Fara slide-uri.

Imbunatatiri optionale: pipeline cu BERT-base; scor combinat retriever + reader; retriever in doi pasi; reguli baseline "what year" -> DATE; stergere `last-checkpoint/` de pe HF.

## Probleme deschise
- Warning HF pe Windows despre symlinks; se poate ignora.
