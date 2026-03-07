# 🧮 Math Mentor — Multimodal AI Math Tutor

> An end-to-end AI application that solves JEE-style math problems, explains solutions step-by-step, and improves over time using RAG, multi-agent system, HITL, and memory.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-green)

## 🎯 Features

- **Multimodal Input**: Text, Image (OCR), or Audio (ASR) input
- **RAG Pipeline**: FAISS-backed retrieval from curated JEE math knowledge base
- **5-Agent System**: Parser → Router → Solver → Verifier → Explainer
- **HITL**: Human-in-the-loop triggers for low confidence, ambiguity, or user request
- **Memory & Self-Learning**: SQLite-backed memory that reuses patterns from past solves
- **Step-by-Step Explanations**: LaTeX-formatted, student-friendly walkthroughs

## 🏗️ Architecture

```mermaid
graph TD
    A[Student Input] --> B{Input Mode}
    B -->|Text| C[Text Cleaner]
    B -->|Image| D[OCR - Tesseract]
    B -->|Audio| E[ASR - Whisper]

    C --> F[Parser Agent]
    D --> F
    E --> F

    D -->|Low Confidence| H[HITL: Review Text]
    E -->|Low Confidence| H
    H --> F

    F -->|Needs Clarification| H
    F --> G[Intent Router Agent]

    G --> I[RAG Retrieval - FAISS]
    G --> J[Memory Retrieval - SQLite]

    I --> K[Solver Agent]
    J --> K

    K --> L[Verifier Agent]
    L -->|Low Confidence| H
    L --> M[Explainer Agent]

    M --> N[Final Answer + Explanation]
    N --> O[User Feedback ✅/❌]
    O --> P[Memory Store]
    P -->|Next Time| J

    style A fill:#667eea,color:#fff
    style H fill:#f59e0b,color:#fff
    style N fill:#10b981,color:#fff
    style P fill:#7c3aed,color:#fff
```

## 📂 Project Structure

```
math-mentor/
├── app.py                      # Main Streamlit application
├── config.py                   # Central configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
├── Dockerfile                  # For HuggingFace Spaces deployment
├── knowledge_base/             # Curated math reference docs
│   ├── algebra_formulas.md
│   ├── probability_rules.md
│   ├── calculus_formulas.md
│   ├── linear_algebra_basics.md
│   ├── trigonometry_formulas.md
│   ├── common_mistakes.md
│   ├── solution_templates.md
│   └── domain_constraints.md
├── rag/                        # RAG pipeline
│   ├── indexer.py              # Build FAISS index from knowledge base
│   └── retriever.py            # Query FAISS index
├── agents/                     # Multi-agent system
│   ├── base.py                 # Base Agent class
│   ├── parser_agent.py         # OCR/ASR cleanup → structured problem
│   ├── router_agent.py         # Topic classification & routing
│   ├── solver_agent.py         # RAG-augmented problem solving
│   ├── verifier_agent.py       # Solution verification & critic
│   ├── explainer_agent.py      # Student-friendly explanations
│   └── orchestrator.py         # Pipeline coordinator
├── input_processing/           # Multimodal input handling
│   ├── ocr.py                  # Image → text (Tesseract)
│   ├── asr.py                  # Audio → text (Whisper)
│   └── text_input.py           # Text cleanup
├── hitl/                       # Human-in-the-loop
│   └── manager.py              # HITL state & triggers
└── memory/                     # Memory & self-learning
    └── store.py                # SQLite-backed memory store
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Tesseract OCR (`brew install tesseract` on macOS)
- ffmpeg for audio processing (`brew install ffmpeg`)

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/math-mentor.git
cd math-mentor

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment
cp .env.example .env
# Edit .env and add your OpenAI API key

# 5. Build the RAG index
python -m rag.indexer

# 6. Run the app
streamlit run app.py
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | ✅ | Your OpenAI API key for GPT-4o-mini and embeddings |

## 🧠 How It Works

### Agent Pipeline

1. **Parser Agent**: Cleans raw input, identifies topic, extracts variables/constraints. Outputs structured JSON.
2. **Intent Router Agent**: Classifies problem sub-type, determines strategy (code execution needed? RAG needed?), generates optimized search query.
3. **Solver Agent**: Uses RAG context + memory + optional SymPy code execution to solve step-by-step.
4. **Verifier Agent**: Independently verifies correctness via substitution or alternative method. Checks edge cases and domain constraints.
5. **Explainer Agent**: Produces student-friendly explanation with LaTeX math, key concepts, common mistakes, and tips.

### HITL Triggers

| Trigger | Stage | Action |
|---------|-------|--------|
| Low OCR confidence (<60%) | Input | User reviews/edits extracted text |
| Low ASR confidence | Input | User confirms transcript |
| Parser detects ambiguity | Parser | User clarifies the question |
| Verifier confidence low (<70%) | Verifier | Warning shown, user can flag |
| User clicks ❌ | Feedback | Correction stored as learning signal |

### Memory & Learning

- Every solved problem is stored with: input, parsed question, RAG context, solution, verification, and feedback
- On new problems, similar past solutions are retrieved and provided as context to the Solver
- OCR/ASR corrections are stored and auto-applied to future extractions
- Incorrect solutions are excluded from future retrieval

## 🐳 Docker Deployment

```bash
docker build -t math-mentor .
docker run -p 7860:7860 -e OPENAI_API_KEY=your-key math-mentor
```

## 📜 License

MIT