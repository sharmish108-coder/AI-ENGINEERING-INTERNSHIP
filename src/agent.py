import json
import re
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from ingest import LocalRetriever

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

# Determine device
device = "cpu"
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"

print(f"Using device: {device}")

# Load Retriever
# Paths will be relative to where the script is executed. 
# Usually, we'll run from the root of the assignment dir.
RETRIEVER = LocalRetriever(kb_dir="knowledge_base", cases_path="resolved_cases.json")

# Load Local Model
MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device != "cpu" else torch.float32).to(device)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0.1,
    repetition_penalty=1.1,
    return_full_text=False
)
llm = HuggingFacePipeline(pipeline=pipe)

class AgentState(TypedDict):
    question: str
    classification: str
    clarification_question: Optional[str]
    sources: List[Dict[str, str]]
    answer: str
    confidence: float
    requires_human: bool
    reason: str
    generation_attempts: int

def triage_node(state: AgentState):
    question = state["question"]
    prompt = f"""<|im_start|>system
You are a triage agent for a support desk. Classify the user's question into exactly one of these categories:
- answerable: The question is about OrbitDesk and seems answerable.
- requires_clarification: The question is too vague or ambiguous.
- requires_escalation: The user asks for a refund, account change, or action outside normal support boundaries.
- out_of_scope: The question is completely unrelated to the product.
Output ONLY the category name.<|im_end|>
<|im_start|>user
Question: {question}<|im_end|>
<|im_start|>assistant
"""
    output = llm.invoke(prompt).strip().lower()
    
    classification = "answerable"
    if "clarification" in output:
        classification = "requires_clarification"
    elif "escalation" in output or "refund" in question.lower() or "outside" in output:
        classification = "requires_escalation"
    elif "out_of_scope" in output or "out of scope" in output:
        classification = "out_of_scope"
        
    return {"classification": classification, "generation_attempts": 0}

def retrieval_node(state: AgentState):
    question = state["question"]
    results = RETRIEVER.retrieve(question, top_k=3)
    return {"sources": results}

def generate_node(state: AgentState):
    question = state["question"]
    sources = state.get("sources", [])
    
    context = ""
    for idx, s in enumerate(sources):
        context += f"Source ID: {s['source_id']}\nPassage: {s['passage']}\n\n"
        
    prompt = f"""<|im_start|>system
You are an OrbitDesk support agent. Answer the user's question using ONLY the provided context. 
If the context does not contain the answer, say "I don't have enough information to answer that."
Include the Source ID in your answer if possible.<|im_end|>
<|im_start|>user
Context:
{context}

Question: {question}<|im_end|>
<|im_start|>assistant
"""
    answer = llm.invoke(prompt).strip()
    return {"answer": answer, "generation_attempts": state.get("generation_attempts", 0) + 1}

def verify_node(state: AgentState):
    # Check if answer says it doesn't have enough information
    answer = state["answer"]
    if "don't have enough information" in answer.lower():
        return {
            "classification": "safe_failure",
            "confidence": 0.0,
            "requires_human": True,
            "reason": "Knowledge base did not contain the answer."
        }
        
    # Basic verification: ensure it references at least one source ID
    sources = state.get("sources", [])
    valid = False
    for s in sources:
        if s["source_id"] in answer:
            valid = True
            break
            
    if valid:
        return {
            "confidence": 0.85,
            "requires_human": False,
            "reason": "Answer generated and verified against source IDs."
        }
    else:
        if state["generation_attempts"] < 2:
            return {"confidence": 0.0, "reason": "Failed verification - no source referenced. Retrying."}
        else:
            return {
                "classification": "safe_failure", 
                "confidence": 0.0, 
                "requires_human": True,
                "reason": "Failed to generate supported answer after retries."
            }

def route_triage(state: AgentState):
    c = state["classification"]
    if c == "answerable":
        return "retrieve"
    return "end"

def route_verify(state: AgentState):
    if state.get("classification") == "safe_failure":
        return "end"
    if state["confidence"] > 0.8:
        return "end"
    return "generate"

# Build Graph
workflow = StateGraph(AgentState)

workflow.add_node("triage", triage_node)
workflow.add_node("retrieve", retrieval_node)
workflow.add_node("generate", generate_node)
workflow.add_node("verify", verify_node)

workflow.set_entry_point("triage")
workflow.add_conditional_edges("triage", route_triage, {"retrieve": "retrieve", "end": END})
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "verify")
workflow.add_conditional_edges("verify", route_verify, {"end": END, "generate": "generate"})

app = workflow.compile()
