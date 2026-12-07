# STATUS

Ultima actualizare: 2026-11-02

## Faza curenta
Faza 6 — demo Gradio (gata, lipsesc capturile de ecran). Urmeaza Faza 7 — analiza erorilor.

## Gata
- Setup, docs, `data.py`, `eda.ipynb` (7 figuri), `preprocess.py`, `evaluate.py` (EM/F1 identic cu HF)
- `baseline.py` (+ `build_baseline` folosit de demo): validation EM 18.98 / F1 24.68
- `reader.py` (`QAReader.answer` / `answer_many`) + `train.py` + `notebooks/train_colab.ipynb`
- Modele pe HF Hub (publice): `dariurs/distilbert-base-uncased-squad` EM 77.61 / F1 85.55; `dariurs/bert-base-uncased-squad` EM 81.22 / F1 88.54
- `retriever.py`: BM25 R@1 75.05 / R@5 91.37 / R@20 96.52; TF-IDF R@1 72.07 / R@5 89.91
- `pipeline.py`: `OpenDomainQA`; 500 intrebari, DistilBERT: EM/F1 57.2/65.8 (k=1), 62.8/69.8 (k=10), paragraf corect 74.6/83.6
- `notebooks/results.ipynb`: reader, retriever, pipeline + 3 figuri `results_*.png`
- `app/app.py`: `python -m app.app`, tab "Pasaj dat" (DistilBERT / BERT-base / Baseline, raspuns evidentiat) + tab "Open-domain" (BM25 top-k + reader, tabel candidati); testat cu `gradio_client`

## In lucru
- Capturi de ecran demo (utilizatorul): `docs/figures/demo_passage.png`, `docs/figures/demo_open_domain.png`

## Urmatorii pasi (de propus planul si de confirmat inainte de implementare)
1. Faza 7 — analiza erorilor in `notebooks/results.ipynb`: exemple concrete baseline vs BERT, erori de granita why/how (EM gresit dar F1 mare), categorii de erori pe un esantion de ~50 de greseli BERT, erori pipeline din paragraf gresit (exemplele din DOCUMENTATION_NOTES sectiunea 7)
2. Faza 8 — README final (How to run) din DEPLOYMENT.md + documentatia finala din DOCUMENTATION_NOTES.md

Imbunatatiri propuse (optionale): scor combinat reader + retriever in pipeline; pipeline cu BERT-base pe Colab; reguli baseline "what year/date" -> DATE; stergere `last-checkpoint/` de pe HF.

## Probleme deschise
- `requirements.txt` contine `torch==2.14.1+cpu` si pachete doar locale; pentru Colab exista `requirements-colab.txt`. De decis la README cum instaleaza profesorul torch.
- Warning HF pe Windows despre symlinks; se poate ignora.
