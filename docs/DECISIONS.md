# DECISIONS

Jurnal de decizii. Format: data — decizie — motiv — alternative respinse.

## 2026-10-26 — Arhitectura: varianta B + D (baseline clasic + retriever/reader)
- **Decizie:** baseline clasic (spaCy/NLTK sentence split + TF-IDF cosine + reguli NER pe tipul intrebarii), reader extractiv DistilBERT si BERT-base fine-tuned, retriever TF-IDF/BM25 pentru open-domain, pipeline complet retriever -> reader, demo Gradio.
- **Motiv:** acopera cerinta (model extractiv bazat pe BERT) si foloseste vizibil NLTK, spaCy, scikit-learn si Hugging Face; baseline-ul clasic da un punct de comparatie, iar retriever-ul extinde proiectul dincolo de "pasaj dat".
- **Alternative respinse:** doar reader fine-tuned (prea putin, fara baseline si fara folosire reala a sklearn/NLTK); retriever dens (DPR) — cost de antrenare prea mare pentru resursele disponibile.

## 2026-10-26 — Dataset: SQuAD v1.1
- **Decizie:** SQuAD v1.1 (train pentru fine-tuning, validation pentru evaluare), incarcat prin Hugging Face `datasets`.
- **Motiv:** standard pentru QA extractiv, fiecare intrebare are raspuns in pasaj, metrici EM/F1 consacrate; paragrafele grupate pe articole Wikipedia permit evaluarea retriever-ului cu Recall@k.
- **Alternative respinse:** SQuAD v2.0 (intrebari fara raspuns complica reader-ul si evaluarea, nu sunt cerute de tema); Natural Questions (prea mare, preprocesare grea).

## 2026-10-26 — Antrenare pe Colab, modele pe Hugging Face Hub
- **Decizie:** fine-tuning pe Google Colab (GPU T4) prin `notebooks/train_colab.ipynb`, care cloneaza repo-ul si ruleaza `python -m src.qa.train`. Modelele antrenate se urca pe HF Hub, niciodata in git.
- **Motiv:** fine-tuning BERT pe SQuAD nu e fezabil pe CPU; HF Hub tine modelele versionate si usor de incarcat in evaluare/demo; repo-ul ramane mic.
- **Alternative respinse:** antrenare locala (prea lenta); modele in git / Git LFS (fisiere mari, limite de stocare); Google Drive (mai greu de incarcat reproductibil din cod).

## 2026-10-26 — Mediu local: CPU only
- **Decizie:** local (Windows, i5-1135G7, 16GB RAM, fara GPU) se dezvolta codul si se testeaza doar pe subseturi mici (~200 exemple); torch instalat in varianta CPU.
- **Motiv:** fara GPU local; subseturile mici permit verificarea rapida a codului inainte de rularea pe Colab.
- **Alternative respinse:** rulari complete locale (ore/zile pe CPU).

## 2026-10-26 — Corpus retriever: paragrafele din SQuAD validation
- **Decizie:** corpusul pentru open-domain contine paragrafele unice din split-ul validation (48 articole, 2067 paragrafe). `build_corpus` accepta mai multe split-uri, deci se poate extinde ulterior cu train.
- **Motiv:** rapid pe CPU, intrebarile de evaluare au paragraful corect in corpus, setup folosit frecvent in proiecte similare.
- **Alternative respinse (deocamdata):** train + validation (~20k paragrafe), mai realist, dar mai lent; ramane optiune de extindere.

## 2026-10-27 — Baseline: TF-IDF antrenat pe propozitiile din train
- **Decizie:** vectorizer-ul TF-IDF al baseline-ului se antreneaza pe propozitiile paragrafelor din train (93.596 propozitii), tokenizare NLTK + PorterStemmer, stopwords sklearn.
- **Motiv:** nimic din datele de evaluare nu influenteaza modelul; IDF calculat pe propozitii, aceeasi unitate pe care o clasificam.
- **Alternative respinse:** fit pe paragrafele din validation (vocabular/IDF din datele de evaluare).

## 2026-10-27 — Baseline: reguli NER din EDA + fallback noun chunk
- **Decizie:** tipul intrebarii (primul cuvant interogativ) decide etichetele NER acceptate; entitatile care apar deja in intrebare sunt eliminate; daca nu exista entitate potrivita, raspunsul e primul noun chunk din propozitia aleasa care nu apare in intrebare. Referinta oficiala ramane varianta cu top-1 propozitie.
- **Motiv:** regulile vin direct din heatmap-ul din EDA (when -> DATE 79%, how many -> CARDINAL 68% etc.); top-1 ramane referinta ca sa nu alegem configuratia privind setul de evaluare.
- **Alternative respinse:** clasificator de tip de raspuns antrenat (iese din ideea de baseline cu reguli); intoarcerea propozitiei intregi (F1 foarte mic, raspunsurile au mediana 2 tokeni).

## 2026-10-27 — Reader: configuratie de antrenare
- **Decizie:** `distilbert-base-uncased` si `bert-base-uncased`; 2 epoci, lr 3e-5, batch 16 (DistilBERT) / 12 (BERT), weight decay 0.01, warmup 10%, max_length 384, stride 128, fp16, seed 42; postprocesare n-best 20, lungime maxima raspuns 30 tokeni. Modele pe Hub: `dariurs/distilbert-base-uncased-squad`, `dariurs/bert-base-uncased-squad`.
- **Motiv:** hiperparametrii standard pentru SQuAD (articolul BERT si exemplele HF), comparabili cu literatura; uncased e varianta clasica din articole; 384/128 acopera 98,3% din perechi intr-o singura fereastra (EDA).
- **Alternative respinse:** cautare de hiperparametri (cost GPU, nu e scopul temei); modele cased (rezultate apropiate, comparatie mai putin directa cu literatura).

## 2026-10-27 — Antrenare: checkpoint-uri pe Hub si requirements separat pentru Colab
- **Decizie:** `hub_strategy="checkpoint"` (ultimul checkpoint urcat pe Hub in timpul antrenarii, reluare cu `--resume-from-hub`); predictiile si metricile se urca in `results/` din repo-ul modelului; Colab instaleaza `requirements-colab.txt` (doar bibliotecile HF fixate + nltk/sklearn), nu `requirements.txt`.
- **Motiv:** sesiunile Colab se pot deconecta; `requirements.txt` local are `torch+cpu` care ar strica GPU-ul pe Colab.
- **Alternative respinse:** checkpoint-uri pe Google Drive (mai greu de reluat din cod); un singur requirements cu marker-e de platforma (fragil).

## 2026-10-27 — Validarea reader-ului cu un model public
- **Decizie:** inainte de antrenare, pipeline-ul de evaluare (`reader.py`: ferestre, offset mapping, n-best) se verifica pe `distilbert/distilbert-base-cased-distilled-squad`, deja antrenat.
- **Motiv:** un bug in postprocesare ar strica toate rezultatele fara sa fie evident; daca obtinem scorurile publicate ale modelului, codul e corect.
- **Rezultat:** EM 78,60 / F1 86,34 pe 500 exemple, fata de 79,1 / 86,9 raportat pe tot setul -> corect.

## 2026-10-27 — Retriever: TF-IDF + BM25 pe aceeasi tokenizare, BM25 implicit in pipeline
- **Decizie:** ambele metode folosesc `tokenize_for_tfidf` (NLTK + stemming, fara stopwords). TF-IDF: 1-2 grame, `sublinear_tf`, fit pe corpusul de paragrafe indexat. BM25: `rank_bm25` cu k1 1,5 / b 0,75 (valorile standard). Pipeline-ul open-domain foloseste BM25 implicit.
- **Motiv:** aceeasi tokenizare face comparatia corecta (diferenta vine doar din ponderare); fit pe corpusul indexat e practica standard in IR si nu foloseste etichete; BM25 a iesit mai bun la toate valorile k.
- **Alternative respinse:** retriever dens (DPR / sentence embeddings), cost de antrenare si iese din cerinta (sklearn); tuning k1/b pe validation (ar fi tuning pe setul de evaluare).

## 2026-10-27 — Pipeline open-domain: scorul reader-ului decide intre paragrafe
- **Decizie:** BM25 aduce top-k paragrafe, reader-ul (DistilBERT implicit) le citeste intr-un singur batch (`QAReader.answer_many`), raspunsul final e cel cu scorul maxim al reader-ului (logit start + logit end). Evaluare pe 500 de intrebari (seed 42) pentru k = 1, 3, 5, 10, plus reader pe paragraful corect pe aceleasi intrebari (limita superioara). Top-k se calculeaza dintr-o singura rulare cu k maxim.
- **Motiv:** abordarea din DrQA (Chen et al., 2017); pe CPU evaluarea costa ~4 s/intrebare la k=10, deci 500 de intrebari (~30 min) e un compromis rezonabil; limita superioara pe acelasi subset separa erorile retriever-ului de cele ale reader-ului.
- **Alternative respinse:** combinatie ponderata scor retriever + scor reader (necesita tuning, de incercat ca imbunatatire); evaluare pe tot setul local (~12 h pe CPU).

## 2026-11-02 — Demo Gradio: incarcare lenesa si baseline inclus
- **Decizie:** la pornire se construieste doar indexul BM25; reader-ele si baseline-ul se incarca la prima folosire (`lru_cache`) si raman in memorie. Baseline-ul apare ca a treia optiune in tab-ul "Pasaj dat". Demo-ul porneste cu `python -m app.app` (am adaugat `app/__init__.py`). Exemplele open-domain sunt alese dintre intrebarile la care sistemul raspunde corect; erorile gasite sunt notate pentru analiza erorilor.
- **Motiv:** pornire rapida pe orice laptop (BERT-base inseamna 420 MB de descarcat, baseline-ul ~30 s de fit TF-IDF); comparatia baseline vs BERT pe aceeasi intrebare e utila la prezentare.
- **Alternative respinse:** incarcarea tuturor modelelor la pornire (~3 min la prima rulare); demo separat pentru baseline.

## 2026-12-08 — Jurnalele de antrenare copiate in repo; figurile in engleza
- **Decizie:** `log_history` din `last-checkpoint/trainer_state.json` (HF Hub) e copiat in `results/training_log_*.json` si folosit pentru figura `training_curves.png`. Textele din toate figurile sunt in engleza (notebook-urile raman in romana). Documentatia finala e generata ca `.docx` (A4, ~11 pagini).
- **Motiv:** profesorul e interesat de antrenare, iar curba de loss era doar pe Hub, in checkpoint-ul care putea fi sters; documentatia e in engleza.
- **Alternative respinse:** re-antrenare cu logging separat (cost GPU fara castig).

## 2026-12-08 — Predare: engleza, requirements pe doua niveluri
- **Decizie:** README, documentatia finala si interfata demo sunt in engleza; documentatia e scurta, cu accent pe dataset, antrenare, rezultate, grafice si erori (demo pe scurt). `requirements.txt` contine doar pachetele folosite direct, cu versiuni fixate; `requirements-lock.txt` pastreaza freeze-ul complet. torch se instaleaza intai din indexul CPU. In demo, `gr.HighlightedText` e inlocuit cu HTML simplu (`<mark>`).
- **Motiv:** profesorul a aratat interes pentru antrenare, date si erori; freeze-ul cu `torch+cpu` si pachete Windows-only putea esua pe alt calculator; `HighlightedText` rupea cuvintele in paragrafele lungi.
- **Alternative respinse:** doar freeze-ul cu `+cpu` scos (fragil intre platforme); documentatie in romana.

## 2026-12-08 — Analiza erorilor: categorii automate + esantion etichetat manual
- **Decizie:** toate greselile BERT-base (EM = 0) primesc o categorie automata dupa raspunsul de referinta cel mai apropiat (too_long, too_short, partial_overlap, wrong_span_same_sentence, wrong_sentence) plus tipul NER spaCy al predictiei si al raspunsului; 50 de greseli (seed 42) sunt etichetate manual (boundary_ok, boundary_bad, distractor, misread_question, annotation), de Claude, verificate de utilizator. Etichetele manuale sunt intr-un fisier separat, ca rularea modulului sa nu le suprascrie. Erorile pipeline-ului se impart dupa rangul BM25 al paragrafului corect si dupa raspunsul DistilBERT pe paragraful corect, fara a rula din nou reader-ul.
- **Motiv:** categoriile automate acopera tot setul si se pot reproduce; cele manuale spun daca o greseala e reala sau doar de granita, ceea ce automat nu se poate decide. Pozitia predictiei e aproximata prin prima aparitie a textului in pasaj (predictiile sunt salvate ca text).
- **Alternative respinse:** doar etichetare manuala (nu acopera tot setul); reantrenarea reader-ului sau rularea din nou cu offset-uri (cost fara castig pentru analiza).

## 2026-10-27 — Checkpoint-urile intermediare de pe HF Hub nu mai sunt necesare
- **Decizie:** folderul `last-checkpoint/` din `dariurs/distilbert-base-uncased-squad` si `dariurs/bert-base-uncased-squad` poate fi sters.
- **Motiv:** contine doar starea pentru reluarea antrenarii (optimizer, scheduler, rng); antrenarea s-a terminat, modelul final e in radacina repo-ului si din el se incarca tot (`QAReader`, demo). Repo-ul devine mai mic pentru descarcare.
- **Alternative respinse:** pastrarea lui (util doar pentru a continua antrenarea, ceea ce nu e in plan).

## 2026-10-27 — Metrici: implementare proprie EM/F1, validata cu HF
- **Decizie:** `src/qa/evaluate.py` implementeaza EM/F1 dupa scriptul oficial SQuAD (normalizare + maxim peste referinte), cu defalcare pe tip de intrebare si lungime pasaj; `--check-hf` compara cu metrica `squad` din HF `evaluate`.
- **Motiv:** avem nevoie de scoruri per exemplu pentru analiza erorilor; validarea arata ca cifrele sunt identice cu cele oficiale.
- **Alternative respinse:** doar HF `evaluate` (nu da scoruri per exemplu).
