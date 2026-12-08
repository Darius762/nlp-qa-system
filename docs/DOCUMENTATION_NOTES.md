# DOCUMENTATION NOTES

Documentatia finala (engleza, Word): `docs/NLP_QA_System_Documentation.docx`, 11 pagini, 9 figuri, 5 tabele. Figurile au textele in engleza.

Material strans pe parcurs pentru documentatia finala. Se completeaza la fiecare etapa; la final se transforma in documentatie.
Figurile se salveaza in `docs/figures/` (PNG, nume descriptive, ex. `eda_context_length.png`) si se listeaza mai jos.

## 1. Introducere
- Tema 15: Question Answering System, extractiv, bazat pe BERT.
- Problema: dat un pasaj si o intrebare, extrage din pasaj fragmentul care raspunde. Extindere open-domain: gasirea pasajului intr-o colectie, apoi extragerea raspunsului.

## 2. Dataset
- SQuAD v1.1 (Rajpurkar et al., 2016), incarcat din Hugging Face (`rajpurkar/squad`).
- Train: 87.599 intrebari. Validation: 10.570 intrebari, 48 articole, 2.067 paragrafe unice (~43 paragrafe/articol, ~5,1 intrebari/paragraf).
- Validation are pana la 3 raspunsuri de referinta per intrebare; EM/F1 se calculeaza fata de cel mai bun dintre ele.
- EDA (`notebooks/eda.ipynb`, validation complet, tokenizare NLTK `word_tokenize`, propozitii NLTK Punkt, NER spaCy `en_core_web_sm`):
  - lungimi (mediana): pasaj 127 tokeni (max 700, ~5 propozitii), intrebare 11, raspuns 2; 73,3% din raspunsuri au <= 3 tokeni
  - 53,2% din intrebari au mai multe raspunsuri de referinta distincte -> EM/F1 = maxim peste referinte
  - intrebare + pasaj in tokeni DistilBERT: mediana 163, p95 299, max 819; doar 1,73% > 384 -> sliding window necesar, dar afecteaza putine exemple
  - tipuri de intrebari: what 57,0%, who 10,5%, when 6,7%, which 6,6%, how many 6,0%, where 4,5%, how 4,1%, why 1,5%, how much 1,5%
  - entitatea raspunsului (NER pe pasaj, entitatea care acopera >= 50% din raspuns): fara entitate 52,8%, DATE 10,0%, ORG 9,3%, PERSON 9,2%, CARDINAL 5,6%, GPE 3,5%
  - tip intrebare -> entitate: when -> DATE 79%, how many -> CARDINAL 68%, who -> PERSON 48% + ORG 16%, how much -> MONEY 34%, where -> GPE/LOC/FAC ~33% + ORG 13%; what -> fara entitate 66%, why -> 97%
  - raspunsul e in prima propozitie in 32,4% din cazuri; trece granita de propozitie doar in 0,19% din cazuri (justifica baseline-ul pe propozitii)
  - corpus retriever: 21-98 paragrafe per articol (medie 43)

## 3. Pipeline (data loading -> preprocessing -> model -> evaluation)
- Data loading: `src/qa/data.py`, cu subset reproductibil (seed) si corpus de paragrafe unice cu `paragraph_id`, plus maparea intrebare -> paragraf corect.
- Preprocessing: `src/qa/preprocess.py` — normalizarea oficiala SQuAD a raspunsurilor, sentence split NLTK Punkt cu offset-uri de caractere, tokenizare NLTK + PorterStemmer pentru TF-IDF, tipul intrebarii (primul cuvant interogativ, cu "how many"/"how much" separat), eticheta NER a unui span.
- Modele: `baseline.py` (TF-IDF + reguli NER), `reader.py` + `train.py` (DistilBERT / BERT-base fine-tuned), `retriever.py` (TF-IDF, BM25), `pipeline.py` (retriever + reader); detalii in sectiunea 4.
- Evaluare: `src/qa/evaluate.py` — EM si F1 pe tokeni dupa normalizare, maxim peste raspunsurile de referinta; defalcare pe tip de intrebare si lungime pasaj (<100, 100-149, 150-199, >=200 cuvinte). Validat: rezultate identice cu metrica `squad` din HF `evaluate`.

## 4. Metode
### 4.1 Baseline clasic
- Pasul 1, selectia propozitiei: TF-IDF (sklearn) pe tokeni NLTK cu stemming, antrenat pe 93.596 propozitii din train; propozitia cu cosine maxim fata de intrebare.
- Pasul 2, extragerea raspunsului: tipul intrebarii -> etichete NER spaCy acceptate (when -> DATE/TIME, how many -> CARDINAL/QUANTITY, how much -> MONEY/CARDINAL/PERCENT/QUANTITY, who/whom/whose -> PERSON/ORG/NORP, where -> GPE/LOC/FAC/ORG); se ia prima entitate potrivita care nu apare deja in intrebare.
- Fallback (what/which/how/why sau fara entitate): primul noun chunk spaCy din propozitie care nu apare in intrebare.
- Varianta top-k: entitatea se cauta in primele k propozitii (k=1 referinta, k=2 testat).
- Rezultat (validation): EM 18,98, F1 24,68; propozitia corecta aleasa in 76,1% din cazuri.
- Interpretare: selectia propozitiei merge relativ bine, pierderea e la extragerea span-ului; regulile NER functioneaza pe tipurile cu entitate clara (when EM 56, how many 43, who 35), iar what/how/why (63% din date) raman slabe (EM 4-11). Asta motiveaza reader-ul BERT, care invata direct span-ul.
### 4.2 Reader (DistilBERT, BERT-base)
- Formulare: QA extractiv = prezicerea pozitiei de start si de end a raspunsului in pasaj; peste encoder se pune un strat liniar (`qa_outputs`) care da doua scoruri per token.
- Intrare: `[CLS] intrebare [SEP] pasaj [SEP]`, max_length 384. Pasajele mai lungi se impart in ferestre care se suprapun cu 128 tokeni (stride), ca raspunsul sa nu fie taiat la granita.
- Etichete la antrenare: offset mapping-ul tokenizer-ului transforma pozitia raspunsului din caractere in tokeni; ferestrele care nu contin raspunsul complet sunt etichetate pe [CLS]. Verificat: 99,4% din ferestre decodeaza exact raspunsul, restul sunt adnotari in mijlocul unui cuvant.
- Inferenta: pentru fiecare fereastra, top-20 start x top-20 end, doar combinatii valide (in pasaj, end >= start, <= 30 tokeni), scor = logit start + logit end; se alege cel mai bun span din toate ferestrele si se mapeaza inapoi in text cu offset-urile.
- Validarea codului: pe un model public antrenat (distilbert-base-cased-distilled-squad) obtinem EM 78,6 / F1 86,3 pe 500 exemple, practic scorurile publicate (79,1 / 86,9).
- Antrenare: `Trainer` HF, 2 epoci, lr 3e-5, warmup 10%, weight decay 0,01, fp16, Colab T4. Modele: `dariurs/distilbert-base-uncased-squad`, `dariurs/bert-base-uncased-squad`.
- Rezultate (validation): DistilBERT EM 77,61 / F1 85,55 (29 min pe T4); BERT-base EM 81,22 / F1 88,54 (63 min). Ambele egale cu valorile din articole (77,7 / 85,8 si 80,8 / 88,5).
### 4.3 Retriever (TF-IDF, BM25)
- Scop: pentru open-domain, gasirea paragrafului relevant dintr-o colectie (2.067 paragrafe din 48 de articole Wikipedia, validation SQuAD).
- Tokenizare comuna: NLTK `word_tokenize` + PorterStemmer, fara stopwords (aceeasi ca la baseline).
- TF-IDF (sklearn): unigrame + bigrame, tf sublinear (1 + log tf), similaritate cosine intre intrebare si paragraf.
- BM25 (rank-bm25, Okapi): saturatia frecventei termenului (k1 = 1,5) si normalizare dupa lungimea documentului (b = 0,75).
- Evaluare: Recall@k (paragraful sursa al intrebarii in top-k), MRR, si Recall@k la nivel de articol.
- Rezultate: BM25 R@1 75,1 / R@5 91,4 / R@20 96,5; TF-IDF 1-2 grame 72,1 / 89,9 / 96,1; TF-IDF unigrame 69,7 / 89,4 / 96,2.
- Interpretare: BM25 e mai bun mai ales la k mic; bigramele ajuta TF-IDF (+2,4 R@1). Articolul corect e gasit in top-1 in ~93% din cazuri, deci greselile sunt intre paragrafe din acelasi articol (lexical foarte asemanatoare). Limitare: intrebarile SQuAD au fost scrise privind paragraful, deci suprapunerea lexicala e mai mare decat in open-domain real.
### 4.4 Pipeline open-domain
- Arhitectura retriever-reader (ca in DrQA, Chen et al., 2017): intrebare -> BM25 top-k paragrafe -> reader-ul citeste toate paragrafele intr-un batch -> raspunsul cu scorul maxim al reader-ului.
- `src/qa/pipeline.py`: clasa `OpenDomainQA` (folosita si in demo), CLI pentru o intrebare (`--question`) sau evaluare.
- Rezultate (500 intrebari, DistilBERT): EM/F1 57,2/65,8 (k=1), 61,2/69,0 (k=3), 62,8/69,8 (k=10); cu paragraful corect dat: 74,6/83,6.
- Interpretare: recall-ul BM25 creste de la 76% la 94% (k 1 -> 10), dar raspunsul vine din paragraful corect doar in ~75% din cazuri la orice k. Scorurile reader-ului nu sunt calibrate intre paragrafe, iar paragrafele din acelasi articol contin span-uri plauzibile (exemplu: "Which NFL team won Super Bowl 50?" -> paragraful clasat primul raspunde "Carolina Panthers", al doilea "Denver"). Pierderea totala fata de limita superioara: ~14 F1, jumatate din retrieval (k=1) si jumatate din alegerea gresita intre paragrafe.

## 5. Rezultate
Cifrele oficiale sunt in `docs/EXPERIMENTS.md`; aici se pun tabelele finale si interpretarea. Tabelele se regenereaza cu `notebooks/results.ipynb`.

| Model | EM | F1 |
|---|---|---|
| Baseline (TF-IDF + NER) | 18,98 | 24,68 |
| DistilBERT | 77,61 | 85,55 |
| BERT-base | 81,22 | 88,54 |

- Salt enorm de la baseline la reader (+59 EM): baseline-ul alege bine propozitia (76%), dar nu stie sa extraga span-ul; BERT invata direct granitele raspunsului.
- BERT-base vs DistilBERT: +3,6 EM / +3,0 F1, la cost ~2x (parametri, timp de antrenare 63 vs 29 min).
- Pe tipuri: baseline-ul e competitiv relativ doar unde regulile NER se aplica (when F1 60, how many 49); pe what/which/how/why e sub 20 F1, iar reader-ul e peste 72 peste tot.
- why/how sunt cele mai grele si pentru BERT (EM 50-68, F1 73-83): raspunsuri lungi, explicative, granite ambigue.
- Lungimea pasajului nu conteaza (variatie < 1,5 F1) -> sliding window-ul nu pierde informatie.

## 6. Analiza erorilor
Cod: `src/qa/error_analysis.py` (tabel pe exemplu + categorii automate + surse de eroare in pipeline), `notebooks/error_analysis.ipynb` (tabele, exemple, figuri). 50 de greseli BERT-base (seed 42) etichetate manual in `results/error_analysis/errors_bert_sample_labels.csv`.

**Suprapunere intre modele (EM, 10.570 intrebari):** DistilBERT + BERT corecte 56,4%, toate trei 16,7%, niciunul 13,2%, doar BERT 7,4%, doar DistilBERT 4,1%, doar baseline 1,0%. Cand baseline-ul are dreptate si BERT nu (159 de cazuri), BERT are de obicei raspunsul, dar cu granite prea largi (ex. "microscopic analysis of oriented thin sections of geologic samples" vs "microscopic analysis").

**Categorii automate (1.985 greseli BERT-base):** too_long 36,8%, too_short 22,3%, partial_overlap 9,3%, wrong_span_same_sentence 15,1%, wrong_sentence 16,5%. 68% din greseli au F1 > 0.
- Why / how / other: F1 - EM = 23 / 15 / 19 puncte (who, when: 3-4) -> raspunsuri-fraza fara limite clare.
- How many / how much: too_short ~40% (se pierde unitatea sau un capat de interval, ex. "587,000" din "415,000 to 587,000").
- Lungimea raspunsului: F1 BERT ~89 pana la 5 tokeni, 80 peste 5 tokeni.
- Distractori: la greselile fara cuvinte comune cu raspuns entitate, 46% din predictii au acelasi tip NER (PERSON 42/66, DATE 25/30) -> modelul stie ce tip se cere, dar alege alta entitate din apropiere (liste de nume, mai multi ani).

**Esantion manual (50 de greseli BERT-base):** boundary_ok 38%, boundary_bad 20%, misread_question 20%, distractor 16%, annotation 6%. 44% din "greseli" (boundary_ok + annotation) ar fi acceptate de un om -> EM estimat ~89,5 in loc de 81,2 (doar orientativ, n = 50). Heuristica automata e consistenta cu etichetele manuale: toate granitele (29) cad in too_long / too_short / partial_overlap, 13 din 18 distractor / misread_question cad in wrong_*; nu poate insa separa granitele acceptabile de cele gresite.
Exemple bune pentru documentatie:
- boundary_ok: "How did the Huguenots defend themselves?" -> "own militia" (ref. "their own militia")
- boundary_bad: "When is the Warsaw Gallery Weekend held?" -> "September" (ref. "last weekend of September")
- distractor: "Who invented the first nuclear reactor?" -> "Arthur H. Compton" (lista de nume, ref. "Enrico Fermi"); "Who was sacked as the first half clock expired?" -> "DeMarcus Ware" (diateza pasiva, ref. "Newton")
- misread_question: "What effect does rubisco's flaw have?" -> da defectul, nu efectul
- annotation: "Which empire bordered the Mongol Empire...?" -> "Khwarezmia" (ref. "Khwarezmid Empire", acelasi lucru)

**Pipeline (BM25 top-10 + DistilBERT, 500 intrebari):** corect 62,8%; din greseli: reader_error 63% (DistilBERT greseste si pe paragraful corect), wrong_paragraph_chosen 22% (raspuns corect pe paragraful corect, dar alt paragraf primeste scor mai mare, ex. "When did Sunday Night Football premiere on NBC?" -> "October 27, 1954"), retriever_miss 16%. La retriever_miss, articolul corect e in top-10 in 79% din cazuri (rang median al paragrafului 29). Concluzie: reader-ul e gatul de sticla, nu retriever-ul; urmeaza scorul combinat, apoi retriever-ul (cautare in doi pasi articol -> paragraf).

## 7. Demo
- `app/app.py` (Gradio 6), pornire `python -m app.app`.
- Tab "Pasaj dat": pasaj + intrebare + model (DistilBERT / BERT-base / Baseline) -> raspuns, scor sau metoda baseline, timp, raspunsul evidentiat in pasaj. Exemple: 4 paragrafe SQuAD + unul propriu despre Universitatea din Craiova (toate cele 3 modele raspund "1947").
- Tab "Open-domain": intrebare + k + reader -> raspuns, paragraful sursa evidentiat, tabel cu toti candidatii (articol, scor BM25, scor reader, raspuns). Lista celor 48 de articole din corpus.
- Modelele se incarca la prima folosire si raman in memorie; dupa incarcare ~1-3 s/raspuns pe CPU.
- Exemple de erori observate in demo (utile la analiza erorilor): "In what country is Normandy located?" -> "England" (paragraf #5 ales in locul celui corect); "Who designed the alternating current induction motor?" -> "Thomas Commerford Martin" (o persoana mentionata in paragraful despre Tesla); "Where did the Normans come from?" -> "French". Folosite in `notebooks/error_analysis.ipynb`, sectiunea 6.
- Capturi de ecran: `docs/figures/demo_passage.png` (pasaj propriu despre Universitatea din Craiova, BERT-base -> "1947"), `docs/figures/demo_open_domain.png` ("When did Nikola Tesla die?", BM25 top-5 + DistilBERT -> "7 January 1943" din paragraful #2: BM25 pune pe locul 1 un paragraf fara raspuns, scor reader -10,42, iar reader-ul alege corect paragraful #2, scor 14,05). Interfata demo e in engleza.

## 8. Concluzii si limitari
Concluzii:
- Fine-tuning-ul BERT pe SQuAD aduce un salt de ~60 de puncte EM fata de baseline-ul clasic; baseline-ul gaseste propozitia buna (76%), dar nu stie granitele raspunsului.
- BERT-base e cu ~3,6 EM peste DistilBERT, la dublul timpului de antrenare si inferenta; DistilBERT e un compromis bun pentru demo pe CPU.
- BM25 e mai bun decat TF-IDF la toate valorile k; cu top-10 paragrafe pipeline-ul pierde ~12 EM fata de paragraful dat.
- Majoritatea erorilor reader-ului sunt de granita, iar ~44% ar fi acceptate de un om -> EM subestimeaza calitatea reala.
- In pipeline, reader-ul (nu retriever-ul) e sursa principala de erori.

Limitari:
- Corpusul open-domain are doar 2.067 paragrafe (validation), nu toata Wikipedia; intrebarile SQuAD au fost scrise privind paragraful, deci suprapunerea lexicala favorizeaza BM25.
- SQuAD v1.1 are mereu raspuns in pasaj; sistemul nu stie sa spuna "nu exista raspuns" (SQuAD v2.0).
- Doar engleza; fara tuning de hiperparametri (setari standard din literatura).
- Pipeline-ul a fost evaluat pe 500 de intrebari si doar cu DistilBERT (cost pe CPU).
- Etichetarea manuala a erorilor e pe 50 de exemple, deci procentele sunt orientative.

Lucrari viitoare: BERT-base in pipeline, scor combinat retriever + reader, retriever dens (DPR) sau in doi pasi (articol -> paragraf), SQuAD v2.0.

## Figuri

| Fisier | Ce arata | Sectiune | Generat de |
|--------|----------|----------|------------|
| `eda_lengths.png` | histograme lungime pasaj / intrebare / raspuns (tokeni NLTK) | 2. Dataset | `notebooks/eda.ipynb` |
| `eda_bert_length.png` | lungime intrebare+pasaj in tokeni DistilBERT, linie la 384 | 2. Dataset / 4.2 Reader | `notebooks/eda.ipynb` |
| `eda_question_types.png` | distributia tipurilor de intrebari | 2. Dataset / 6. Erori | `notebooks/eda.ipynb` |
| `eda_answer_entities.png` | tipul entitatii spaCy din raspuns | 2. Dataset / 4.1 Baseline | `notebooks/eda.ipynb` |
| `eda_qtype_entity_heatmap.png` | % entitate raspuns per tip de intrebare (baza regulilor baseline) | 4.1 Baseline | `notebooks/eda.ipynb` |
| `eda_answer_sentence_position.png` | in a cata propozitie e raspunsul | 4.1 Baseline | `notebooks/eda.ipynb` |
| `eda_paragraphs_per_article.png` | paragrafe per articol in corpusul retriever | 4.3 Retriever | `notebooks/eda.ipynb` |
| `results_f1_by_question_type.png` | F1 baseline vs DistilBERT vs BERT pe tip de intrebare | 5. Rezultate | `notebooks/results.ipynb` |
| `results_retriever_recall.png` | Recall@k TF-IDF (1-2 grame, unigrame) vs BM25 | 4.3 Retriever / 5. Rezultate | `notebooks/results.ipynb` |
| `results_pipeline_topk.png` | pipeline BM25 + DistilBERT: Recall@k, EM, F1 vs k + limita superioara | 4.4 Pipeline / 5. Rezultate | `notebooks/results.ipynb` |
| `architecture.png` | diagrama arhitecturii (pasaj dat + open-domain) | 1. Introducere | `notebooks/results.ipynb` |
| `training_curves.png` | loss la antrenare + learning rate, DistilBERT si BERT-base | 4.2 Reader | `notebooks/results.ipynb` (din `results/training_log_*.json`) |
| `demo_passage.png` | demo Gradio, tab "Pasaj dat" | 7. Demo | captura de ecran |
| `demo_open_domain.png` | demo Gradio, tab "Open-domain" | 7. Demo | captura de ecran |
| `errors_model_overlap.png` | ce combinatii de modele raspund exact corect la aceeasi intrebare | 6. Erori | `notebooks/error_analysis.ipynb` |
| `errors_bert_categories.png` | categorii automate de erori BERT-base, pe tip de intrebare | 6. Erori | `notebooks/error_analysis.ipynb` |
| `errors_bert_manual_sample.png` | 50 de greseli BERT-base etichetate manual | 6. Erori | `notebooks/error_analysis.ipynb` |
| `errors_pipeline_sources.png` | sursa erorilor in pipeline (reader / paragraf gresit / retriever) | 4.4 Pipeline / 6. Erori | `notebooks/error_analysis.ipynb` |

## Observatii de mentionat in documentatie
- Antrenarea s-a facut pe Colab (T4); local doar CPU, deci local s-a testat pe subseturi mici.
- Corpusul open-domain foloseste paragrafele din validation (vezi `docs/DECISIONS.md`).
