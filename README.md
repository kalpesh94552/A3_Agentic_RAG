# Agentic RAG System Assignment

This project demonstrates an Agentic Retrieval-Augmented Generation (RAG) system using Azure OpenAI, Pinecone, LangGraph, and MLflow. It includes knowledge base indexing, agentic retrieval, answer generation, self-critique, refinement, and experiment tracking.

## Prerequisites
- Python 3.10+
- Azure OpenAI account (for embeddings and LLM)
- Pinecone account (for vector DB)
- Google API key (for Gemini self-critique)
- All API keys set in a `.env` file or as environment variables

## Installation
1. Clone this repository and navigate to the project directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Environment Setup
Create a `.env` file in the project root with the following (replace with your actual keys):
```
AZURE_OPENAI_API_KEY=your-azure-openai-key
AZURE_OPENAI_ENDPOINT=your-azure-endpoint
GOOGLE_API_KEY=your-google-api-key
PINECONE_API_KEY=your-pinecone-key
```

## Usage
### 1. Index the Knowledge Base
Run the following notebook cell or script to embed and upload the KB to Pinecone:
```python
import sys
import subprocess
result = subprocess.run([sys.executable, "index_kb.py"], capture_output=True, text=True)
print(result.stdout)
if result.stderr:
    print("Error:\n", result.stderr)
```

### 2. Run the Agentic RAG Pipeline
You can run the agentic workflow from the notebook or as a script:
```python
import sys
import subprocess
result = subprocess.run([sys.executable, "agentic_rag_azure.py"], capture_output=True, text=True)
print(result.stdout)
if result.stderr:
    print("Error:\n", result.stderr)
```

Or, run the script directly:
```bash
python agentic_rag_azure.py
```

### 3. Interactive Notebook
Open `assignment3_v2.ipynb` in Jupyter or VS Code and run the cells sequentially. Use the provided widgets for environment setup, indexing, querying, and log viewing.

### 4. View Experiment Logs
Start the MLflow UI to view experiment logs:
```bash
mlflow ui
```
Then open [http://localhost:5000](http://localhost:5000) in your browser.

## Notes
- Ensure `self_critique_loop_dataset.json` is present in the project directory.
- Update the Pinecone region/cloud in the code if your account uses a different region.
- All API keys must be valid and active.
- For troubleshooting, check error messages printed in the notebook/script output.

## Files
- `index_kb.py` — Indexes the KB into Pinecone
- `agentic_rag_azure.py` — Runs the agentic RAG workflow
- `assignment3_v2.ipynb` — Interactive notebook for the assignment
- `requirements.txt` — Python dependencies
- `.env` — Environment variables (not committed)

---

**For any issues, please check the error output or consult the code comments.**
