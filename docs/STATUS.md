# STATUS

Ultima actualizare: 2026-12-08

## Faza curenta
Faza 7 — analiza erorilor (gata, de verificat de utilizator). Urmeaza Faza 8 — README final si documentatie.

## Gata
- Setup, docs, `data.py`, `eda.ipynb` (7 figuri), `preprocess.py`, `evaluate.py` (EM/F1 identic cu HF)
- `baseline.py` (+ `build_baseline` folosit de demo): validation EM 18.98 / F1 24.68
- `reader.py` (`QAReader.answer` / `answer_many`) + `train.py` + `notebooks/train_colab.ipynb`
- Modele pe HF Hub (publice): `dariurs/distilbert-base-uncased-squad` EM 77.61 / F1 85.55; `dariurs/bert-base-uncased-squad` EM 81.22 / F1 88.54
- `retriever.py`: BM25 R@1 75.05 / R@5 91.37 / R@20 96.52; TF-IDF R@1 72.07 / R@5 89.91
- `pipeline.py`: `OpenDomainQA`; 500 intrebari, DistilBERT: EM/F1 57.2/65.8 (k=1), 62.8/69.8 (k=10), paragraf corect 74.6/83.6
- `notebooks/results.ipynb`: reader, retriever, pipeline + 3 figuri `results_*.png`
- `app/app.py`: `python -m app.app`, tab "Pasaj dat" + tab "Open-domain"
- `error_analysis.py` + `notebooks/error_analysis.ipynb` + 4 figuri `errors_*.png`: 59% din greselile BERT sunt de granita; esantion manual 50 -> 46% acceptabile; in pipeline 63% din erori vin din reader, 16% din retriever

## In lucru
- Utilizatorul: verifica etichetele manuale din `results/error_analysis/errors_bert_sample_labels.csv`
- Utilizatorul: capturi de ecran demo `docs/figures/demo_passage.png`, `docs/figures/demo_open_domain.png`

## Urmatorii pasi (de propus planul si de confirmat inainte de implementare)
1. Faza 8 — README final (How to run) din DEPLOYMENT.md; sectiunea 8 "Concluzii si limitari" din DOCUMENTATION_NOTES; apoi documentatia finala
2. Decizie la README: cum instaleaza profesorul torch (vezi Probleme deschise)

Imbunatatiri propuse (optionale), in ordinea data de analiza erorilor: pipeline cu BERT-base (reader-ul e sursa principala de erori); scor combinat retriever + reader (40/500 raspunsuri luate din paragraful gresit); retriever in doi pasi articol -> paragraf; reguli baseline "what year/date" -> DATE; stergere `last-checkpoint/` de pe HF.

## Probleme deschise
- `requirements.txt` contine `torch==2.14.1+cpu` si pachete doar locale; pentru Colab exista `requirements-colab.txt`. De decis la README cum instaleaza profesorul torch.
- Warning HF pe Windows despre symlinks; se poate ignora.
