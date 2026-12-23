# Crop Recommendation AI

**Synthetic-data-driven testing for AI-based crop recommendation, built with FastAPI and LangChain.**

Enter soil nutrients and weather conditions, and the app recommends a crop from 22 options. Three models vote on the answer: one trained on real data, one on synthetic data, and one on both. A built-in test bench then checks whether the synthetic data can be trusted, and an AI assistant explains each recommendation in plain language.

## Why this project

Crop-recommendation models need farm data, and that data is often scarce, private or expensive. **Synthetic data** (artificial rows that imitate real data) is one proposed fix, but a model trained on fake data can look fine and still fail on real farms.

This project answers one question: **how do you prove synthetic data is good enough?**

The Kaggle dataset used here is clean enough that real data alone already reaches about 99% accuracy. It is used deliberately as a **controlled testbed**: because real data is available, the synthetic-trained model can be measured against it. The project is about *validating* synthetic data, not replacing a dataset that already exists.


## Features

- **Crop recommendation** with three models, a soft-vote consensus, and warnings when models disagree or the input is unusual.
- **Interactive gauges** showing where each of your inputs sits against the crop's typical range.
- **Synthetic data generator** (per-crop Gaussian with Ledoit-Wolf covariance), also available as an API.
- **Test bench**: fidelity (KS test, correlation drift), train-on-synthetic-test-on-real utility, noise robustness, and edge-case scenarios, each with pass/fail.
- **AI advisor** (LangChain): structured, grounded advice using retrieved crop notes, streamed to the UI.
- **Free-text input**: describe a field in your own words and the numbers are extracted.
- **Chat assistant**: a tool-calling agent with session memory that can run predictions and tests.
- **Scenario generator**: an LLM proposes typical, edge and adversarial cases, and every case is re-validated against the allowed ranges.
- **Works offline**: with no API key, every AI feature falls back to rule-based logic.

## Architecture

### System overview

```mermaid
flowchart TB
    UI["Web UI (HTML, CSS, JS)<br/>Recommend · Assistant · Test bench"]

    subgraph API["FastAPI service"]
        R["Routers<br/>predict · ai · testing"]
        V["Pydantic validation<br/>strict input ranges"]
    end

    subgraph ML["ML layer (scikit-learn)"]
        P["Prediction service<br/>3 models + soft vote"]
        T["Testing service<br/>KS · train-on-synthetic · robustness"]
        G["Synthetic generator<br/>Gaussian + Ledoit-Wolf"]
    end

    subgraph AI["AI layer (LangChain)"]
        ADV["Advisor chain<br/>structured output"]
        RAG["RAG retriever<br/>TF-IDF or embeddings"]
        PAR["Free-text parser"]
        AG["Agent + tools<br/>session memory"]
    end

    LLM["LLM provider<br/>Groq · Gemini · OpenAI · Anthropic · Ollama<br/>rule-based fallback if unavailable"]
    ART[("artifacts/<br/>models + metrics")]
    DATA[("data/<br/>real CSV · train · test · synthetic")]

    UI -->|"REST + SSE"| R
    R --> V
    V --> P
    R --> T
    R --> ADV
    R --> PAR
    R --> AG
    ADV --> RAG
    AG --> P
    AG --> T
    AG --> RAG
    ADV -.-> LLM
    PAR -.-> LLM
    AG -.-> LLM
    P --> ART
    T --> DATA
    G --> DATA
```

### Training pipeline

Synthetic data is generated from the **training split only**, so the test set can never leak into it.

```mermaid
flowchart LR
    A["crop_recommendation.csv<br/>2,200 real rows"] --> B["Stratified split<br/>80 / 20, seed 42"]
    B --> C["Train: 1,760 rows"]
    B --> D["Test: 440 rows<br/>never used for training"]
    C --> E["Synthetic generator<br/>per-crop Gaussian<br/>+ Ledoit-Wolf covariance"]
    E --> F["Synthetic: 2,112 rows"]
    C --> M1["Model: Real"]
    F --> M2["Model: Synthetic"]
    C --> M3["Model: Hybrid"]
    F --> M3
    M1 --> EV["Evaluate all three<br/>on the real test set"]
    M2 --> EV
    M3 --> EV
    D --> EV
```

### Request flow: "Explain this with AI"

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant M as 3 models
    participant K as Knowledge base (RAG)
    participant L as LLM
    U->>A: POST /api/v1/advice/stream (7 inputs)
    A->>M: predict + feature fit
    A->>K: retrieve crop notes
    A->>L: prompt = prediction + notes
    L-->>A: tokens
    A-->>U: server-sent events
    Note over A,L: If the LLM fails, a rule-based advisor answers instead
```

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI, Pydantic v2|
| ML and statistics | scikit-learn, NumPy, pandas, SciPy|
| AI / LLM | LangChain |
| LLM providers | Groq, Gemini, OpenAI, Anthropic, or offline |
| Retrieval | TF-IDF (offline) or OpenAI embeddings with `InMemoryVectorStore` |
| Frontend | HTML, CSS, vanilla JavaScript |
| Testing | pytest, httpx, a scripted fake chat model |
| Hosting | Render |

## Getting started

### 1. Install

```bash
git clone https://github.com/15-kamal/crop-reco-ai.git
cd crop-reco-ai
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the app and http://127.0.0.1:8000/docs for the interactive API docs. On the first start the app generates the synthetic data and trains the three models (about 5 seconds). You can also do this manually:

```bash
python -m scripts.train_all
```


## Project structure

```
crop-reco-ai/
├── app/
│   ├── main.py                FastAPI app and startup
│   ├── config.py              Settings (.env, environment)
│   ├── schemas.py             Request and response models
│   ├── core/constants.py      Feature names and valid ranges
│   ├── services/
│   │   ├── synthetic.py       Synthetic data generator
│   │   ├── training.py        Real / synthetic / hybrid training
│   │   ├── registry.py        Loads models once at startup
│   │   ├── predict.py         Voting, feature fit, warnings
│   │   └── testing.py         Synthetic-data test suite
│   ├── ai/
│   │   ├── llm.py             LLM provider factory
│   │   ├── knowledge.py       RAG knowledge base and retriever
│   │   ├── advisor.py         Advisor chain and rule-based fallback
│   │   ├── parser.py          Free text to inputs
│   │   ├── scenarios.py       Test scenario generator
│   │   └── agent.py           Tool-calling agent
│   ├── routers/               predict, ai, testing endpoints
│   └── static/                index.html, styles.css, app.js
├── scripts/                   train_all.py, run_tests_report.py
├── tests/                     43 pytest tests
├── data/crop_recommendation.csv
├── requirements.txt
└── requirements-dev.txt
```

Generated at runtime (not committed): `artifacts/` (trained models, metrics) and `data/train.csv`, `data/test.csv`, `data/synthetic_data.csv`.


## Future work

- Test when synthetic data actually helps: train on 5%, 10%, 25% and 50% of the real data, with and without augmentation.
- Try stronger generators (Gaussian mixtures, copulas, CTGAN).
- Add SHAP explanations and probability calibration.
- Add authentication and rate limiting for public deployments, and persistent chat memory.
