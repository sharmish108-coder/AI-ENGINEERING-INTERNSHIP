# OrbitDesk Support Agent Network

This repository contains a local-first AI support agent built for OrbitDesk. It uses a graph-based workflow (LangGraph) to triage, retrieve information, and generate verified answers using local Hugging Face models.

## AI Usage Disclosure
This assignment was completed with the assistance of an AI coding assistant (Google Antigravity IDE) for planning, scaffolding the graph structure, and writing boilerplate code.

## Architecture

The workflow is implemented using **LangGraph** and runs entirely locally. It uses:
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` for lightweight, fast embeddings.
- **Language Model**: `HuggingFaceTB/SmolLM2-360M-Instruct` for local text generation on CPU/MPS/CUDA.

### Workflow Nodes
1. **Triage**: Classifies the incoming user request into one of four categories (`answerable`, `requires_clarification`, `requires_escalation`, `out_of_scope`).
2. **Retrieval**: If answerable, searches the Markdown knowledge base and resolved cases using vector similarity.
3. **Generate**: Generates an answer exclusively from the retrieved sources.
4. **Verify**: Checks if the answer contains a source reference and is supported. If it fails, the graph can retry generation or fallback to a safe failure.

## Setup Instructions

1. Ensure you have Python 3.9+ installed.
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Note on Hardware: The application runs automatically on CPU. If you have an Apple Silicon Mac (M1/M2/M3), PyTorch will automatically use the `mps` device. If a CUDA GPU is present, it will use `cuda`. RAM usage is approximately 4-6 GB.

## Running the Application

You can run the test cases locally by executing:
```bash
python3 src/main.py
```
This will process the five questions from `sample_questions.json` and save the structured outputs to `test_results.json`.
The application requires network access only for the *first* run to download the Hugging Face models. Once downloaded, you can disable the network and run the script locally.

## Design Trade-offs and Limitations

- **Trade-off (Model Size vs Quality)**: I selected a very small 360M parameter model instead of an 8B model to ensure fast inference speeds and strictly fit within local disk space limits. The trade-off is a reduction in reasoning capabilities, making prompt engineering crucial.
- **Known Limitation**: The verification step relies on simple heuristics (checking if a source ID is present in the response string) rather than having the LLM deeply critique the generated answer. While fast and deterministic, it might pass hallucinations if the model simply invents a source ID.
- **Future Improvements**: Given more time, I would implement a dedicated critique node using a smaller, specialized verification model to cross-check factual consistency between the generated answer and the source texts. I would also add a proper vector database like Chroma or FAISS for scalability.
# AI-ENGINEERING-INTERNSHIP
