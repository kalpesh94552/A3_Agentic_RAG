import os
import json
from typing import TypedDict, List, Dict

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from openai import AzureOpenAI
import google.generativeai as genai
from pinecone import Pinecone

import mlflow

# Set up environment variables (assume set externally)
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Initialize clients
azure_client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-02-01",
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

genai.configure(api_key=GOOGLE_API_KEY)
gemini_model = genai.GenerativeModel('gemini-1.5-flash')  # Using a suitable Gemini model

pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "rag-index"
index = pc.Index(index_name)

# Embedding function
def get_embedding(text: str) -> List[float]:
    response = azure_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# State definition
class State(TypedDict):
    query: str
    snippets: List[Dict[str, str]]
    answer: str
    critique: str
    refined: bool

# Nodes
def retriever_node(state: State) -> Dict:
    query_emb = get_embedding(state["query"])
    results = index.query(vector=query_emb, top_k=5, include_metadata=True)
    snippets = [{"id": match["id"], "text": match["metadata"]["text"]} for match in results["matches"]]
    return {"snippets": snippets}

def llm_answer_node(state: State) -> Dict:
    context = "\n\n".join([f"[{snippet['id']}] {snippet['text']}" for snippet in state["snippets"]])
    prompt = (
        f"Answer the following query using the provided context. "
        f"Cite the relevant snippets using [KBxxx] format where xxx is the id.\n\n"
        f"Query: {state['query']}\n\n"
        f"Context:\n{context}"
    )
    response = azure_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    answer = response.choices[0].message.content
    return {"answer": answer}

def self_critique_node(state: State) -> Dict:
    prompt = (
        f"Review the following answer for the query: '{state['query']}'.\n\n"
        f"Answer: {state['answer']}\n\n"
        f"Determine if the answer is COMPLETE (fully addresses the query with no gaps) "
        f"or needs REFINE (missing information or incomplete). "
        f"Output only 'COMPLETE' or 'REFINE'."
    )
    response = gemini_model.generate_content(prompt)
    critique = response.text.strip()
    return {"critique": critique}

def refinement_node(state: State) -> Dict:
    query_emb = get_embedding(state["query"])
    results = index.query(vector=query_emb, top_k=6, include_metadata=True)
    new_snippet = [{"id": results["matches"][5]["id"], "text": results["matches"][5]["metadata"]["text"]}]
    all_snippets = state["snippets"] + new_snippet
    context = "\n\n".join([f"[{snippet['id']}] {snippet['text']}" for snippet in all_snippets])
    prompt = (
        f"Refine the answer for the query using the updated context. "
        f"Cite the relevant snippets using [KBxxx] format where xxx is the id.\n\n"
        f"Query: {state['query']}\n\n"
        f"Previous Answer (for reference): {state['answer']}\n\n"
        f"Updated Context:\n{context}"
    )
    response = azure_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    refined_answer = response.choices[0].message.content
    return {"answer": refined_answer, "refined": True}

# Conditional edge
def decide_to_refine(state: State) -> str:
    if state["critique"] == "COMPLETE":
        return "end"
    return "refinement"

# Build the graph
workflow = StateGraph(State)
workflow.add_node("retriever", retriever_node)
workflow.add_node("llm_answer", llm_answer_node)
workflow.add_node("critique", self_critique_node)
workflow.add_node("refinement", refinement_node)

workflow.set_entry_point("retriever")
workflow.add_edge("retriever", "llm_answer")
workflow.add_edge("llm_answer", "critique")
workflow.add_conditional_edge(
    "critique",
    decide_to_refine,
    {"end": END, "refinement": "refinement"}
)
workflow.add_edge("refinement", END)

# Compile the graph with memory (for potential multi-run, but simple here)
app = workflow.compile(checkpointer=MemorySaver())

# Function to run a query with MLflow logging
def run_agentic_rag(query: str) -> str:
    with mlflow.start_run(run_name=f"Query: {query[:50]}"):
        mlflow.log_param("query", query)
        
        inputs = {"query": query, "refined": False}
        output = app.invoke(inputs)
        
        # Log retrieved snippets
        mlflow.log_param("retrieved_snippets", json.dumps(output["snippets"]))
        
        # Log model outputs
        mlflow.log_param("initial_answer", output.get("answer", ""))
        mlflow.log_param("critique", output.get("critique", ""))
        
        # Log refinement if occurred
        if output["refined"]:
            mlflow.log_param("status", "REFINED")
            mlflow.log_param("refined_answer", output["answer"])
        else:
            mlflow.log_param("status", "COMPLETE")
        
        # Log final answer as artifact (for longer text)
        with open("final_answer.txt", "w") as f:
            f.write(output["answer"])
        mlflow.log_artifact("final_answer.txt")
        os.remove("final_answer.txt")
        
        return output["answer"]

# Sample queries execution (run in script or notebook)
if __name__ == "__main__":
    sample_queries = [
        "What are best practices for caching?",
        "How should I set up CI/CD pipelines?",
        "What are performance tuning tips?",
        "How do I version my APIs?",
        "What should I consider for error handling?"
    ]
    
    for query in sample_queries:
        print(f"\nQuery: {query}")
        answer = run_agentic_rag(query)
        print(f"Answer: {answer}")