
# Vaidh – AI-Powered Legal Assistant

**Vaidh** is an AI-powered legal research and document analysis application developed as part of the Applied AI Developer Assignment by **Exploration Lab, IIT Kanpur**.

The application is designed to simplify legal workflows by helping lawyers process legal documents, search relevant court judgments, identify conflicting claims, verify supporting evidence, and extract meaningful insights from legal meeting transcripts.

## Key Features

- **Document Processing:** Extracts text from PDF documents using text extraction and OCR, with support for identifying important entities such as names, dates, amounts, and legal references.

- **Legal Research:** Supports Sparse, Dense, and Hybrid search to retrieve relevant passages from a legal document library.

- **Graph-Based Retrieval:** Uses knowledge graph relationships to connect judgments, legal references, and statutory provisions.

- **AI-Based Passage Ranking:** Uses a trained relevance model to improve the ranking of useful legal search results.

- **Document Comparison:** Identifies differences in payment claims, amounts, dates, and other information across documents.

- **Evidence Verification:** Checks whether a cited passage supports a particular statement and highlights unsupported claims.

- **Meeting Analysis:** Uses semantic role classification to identify facts, legal references, decisions, action items, risks, deadlines, and other important information from meeting transcripts.

- **Client Data Separation:** Maintains separation between different clients' private documents and generated results.

- **Source-Based Results:** Connects extracted information and search results to their original source passages for verification.

## Objective

The main objective of **Vaidh** is to make legal research and document review more organised, efficient, and evidence-based while ensuring that users can trace important information back to its original source.

## Project Information

| Category | Details |
|---|---|
| Project Name | Vaidh – AI-Powered Legal Assistant |
| Project Type | Applied AI / Machine Learning / LegalTech |
| Assignment | Applied AI Developer Assignment |
| Institution | Exploration Lab, IIT Kanpur |

---

**Note:** This project was developed as part of an applied AI assignment to explore the use of artificial intelligence and machine learning in legal research and document analysis.

## Run locally

Tested on macOS 13.7.8 x86_64 with 8 GB RAM and CPU-only inference. Create the environment and install dependencies:

```sh
conda create -n vaidh python=3.11 tesseract -y
conda activate vaidh
pip install -r requirements.txt
```

The repository includes the project data and trained weights. Tesseract language data is in `tessdata/`; models used by the underlying libraries may be downloaded from Hugging Face on first use.

Start the app with:

```sh
streamlit run app.py
```

To reset the demo trace, stop the app, remove `artifacts/task5/trace.jsonl`, and restart it.

## Reproduce and evaluate

Run these commands from the repository root, in order:

```sh
python task1.py
python search.py build
python search.py eval
python train_roles.py
python train_reranker.py
python matters.py
python graph.py
```

Training can take several hours on CPU. Seeds are fixed, though small numerical differences are possible. `train_reranker.py` uses `artifacts/task3/pairs_checked.jsonl`.

## AI assistance and labels

Code was written with AI assistance (Claude). Reranker pairs were drafted with AI; 9 of 64 were manually checked and 55 were AI-labelled. `review_pairs.py` provides manual review, and `apply_labels.py` recreates the label file. See `REPORT.pdf` for results and limitations.
