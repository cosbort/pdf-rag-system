# PDF RAG System

Un progetto end-to-end di **Retrieval-Augmented Generation (RAG)** per interrogare documenti PDF con un approccio orientato a **prodotto, qualità ingegneristica e misurabilità**.

> Obiettivo: mostrare come progettare e consegnare una feature AI “production-minded”, non solo un prototipo.

---

## Perché questo progetto è rilevante in un processo di selezione tecnico

Questo repository riflette competenze utili in contesti ad alta ownership e forte attenzione all’impatto:

- **Impatto utente**: interfaccia Streamlit pronta all’uso per caricare PDF, fare domande, iterare rapidamente.
- **Qualità delle risposte**: pipeline RAG con chunking configurabile, retrieval vettoriale e multi-query retrieval.
- **Efficienza operativa**: supporto cache per ridurre latenza/costo su query ripetute.
- **Pensiero sperimentale**: modulo di evaluation per confrontare configurazioni e migliorare il sistema in modo data-driven.
- **Architettura modulare**: componenti separati (loader, vector store, generator, retrieval avanzato, valutazione, UI/CLI).

---

## Demo veloce (2 minuti)

1. Installa dipendenze.
2. Configura `OPENAI_API_KEY`.
3. Avvia Streamlit.
4. Carica 1–2 PDF e fai domande in linguaggio naturale.

```bash
# 1) installazione
pip install -r requirements.txt

# 2) variabile ambiente
echo "OPENAI_API_KEY=your_api_key_here" > .env

# 3) avvio UI
streamlit run streamlit_app/app.py
```

---

## Funzionalità principali

- Upload e parsing di documenti PDF
- Chunking configurabile (`chunk_size`, `chunk_overlap`)
- Indicizzazione vettoriale con **FAISS** o **Chroma**
- Query answering contestuale via LLM
- **Advanced retrieval (multi-query)**
- **Cache layer** per performance e cost optimization
- Interfaccia **CLI** per automazione e scripting
- Modulo di **evaluation** per analisi prestazioni

---

## Stack tecnico

- **Python 3.12**
- **LangChain ecosystem** (`langchain`, `langchain-openai`, `langchain-community`)
- **FAISS** / **Chroma**
- **Streamlit** per UI
- **PyPDF** per ingestion
- **Poetry** o `requirements.txt` per dependency management

---

## Setup completo

### 1) Clona repository

```bash
git clone https://github.com/cosbort/pdf-rag-system.git
cd pdf-rag-system
```

### 2) Installa dipendenze

```bash
# Opzione A: pip
pip install -r requirements.txt

# Opzione B: Poetry
poetry install
```

### 3) Configura environment

```bash
echo "OPENAI_API_KEY=your_api_key_here" > .env
mkdir -p documents vector_db
```

---

## Utilizzo

### A) Interfaccia Streamlit

```bash
# Python
python run_streamlit_app.py

# oppure
streamlit run streamlit_app/app.py

# oppure con Poetry
poetry run streamlit run streamlit_app/app.py
```

Con la UI puoi:
- caricare PDF,
- creare/aggiornare indice,
- fare domande sui documenti,
- visualizzare fonti recuperate,
- esportare la cronologia chat.

### B) CLI: indicizzazione

```bash
python cli.py index --pdf_dir "./documents" --index_type faiss
```

Opzioni principali:
- `--pdf_dir`: cartella PDF
- `--index_type`: `faiss` o `chroma`
- `--persist_dir`: cartella indice (default `./vector_db`)
- `--chunk_size`: dimensione chunk
- `--chunk_overlap`: overlap chunk

### C) CLI: sessione interattiva

```bash
python cli.py interactive --index_type faiss --persist_dir "./vector_db" --k 4 --use_cache --use_multi_query
```

### D) CLI: cache

```bash
python cli.py cache --stats
python cli.py cache --clear
```

---

## Struttura del codice

- `pdf_loader.py` → ingestion e preprocessing PDF
- `vector_store.py` → creazione e persistenza indice vettoriale
- `rag_generator.py` → orchestrazione retrieval + generation
- `advanced_retrieval.py` → tecniche avanzate (multi-query)
- `cache_manager.py` → cache query/risposte
- `evaluation.py` → valutazione qualità/performance
- `cli.py` → automazione da terminale
- `streamlit_app/` → applicazione UI

---

## Trade-off progettuali (engineering mindset)

- **Semplicità vs accuratezza**: default orientati a time-to-value rapido, con parametri tunabili per use case complessi.
- **Latenza vs qualità**: multi-query migliora recall ma può aumentare costo/tempo.
- **Produttività vs robustezza**: Streamlit accelera iterazione prodotto; CLI abilita reproducibility e batch workflows.

---

## Possibili estensioni

- Test automatici end-to-end su dataset di benchmark
- Observability (latency, token usage, retrieval hit-rate)
- Guardrail e citation quality checks
- Dockerizzazione + deploy cloud
- Supporto multi-tenant e policy di sicurezza per documenti sensibili

---

## Requisiti

- Python `~3.12.3`
- OpenAI API key

---

## Licenza

MIT
