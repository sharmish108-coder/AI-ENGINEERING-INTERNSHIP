import json
import os
import time
from agent import app

def process_question(question: str):
    print(f"\nProcessing question: {question}")
    start_time = time.time()
    
    # Initialize state
    initial_state = {
        "question": question,
        "classification": "",
        "clarification_question": None,
        "sources": [],
        "answer": "",
        "confidence": 0.0,
        "requires_human": False,
        "reason": "",
        "generation_attempts": 0
    }
    
    # Run graph
    print("Executing graph nodes...")
    final_state = initial_state
    for event in app.stream(initial_state, {"recursion_limit": 10}):
        for node_name, state_update in event.items():
            print(f"  -> Node executed: {node_name}")
            final_state.update(state_update)
            
    end_time = time.time()
    print(f"Execution took {end_time - start_time:.2f} seconds.")
    
    # Format output to match schema
    output = {
        "classification": final_state["classification"],
        "answer": final_state.get("answer", "No answer generated."),
        "sources": [
            {
                "source_id": s["source_id"],
                "passage": s["passage"]
            } for s in final_state.get("sources", [])
        ],
        "confidence": final_state.get("confidence", 0.0),
        "requires_human": final_state.get("requires_human", False),
        "reason": final_state.get("reason", "")
    }
    
    # Validation step to ensure answer is present
    if not output["answer"]:
        if output["classification"] == "requires_clarification":
            output["answer"] = "Could you please clarify your request?"
        elif output["classification"] == "requires_escalation":
            output["answer"] = "I need to escalate this issue to a human agent."
        elif output["classification"] == "out_of_scope":
            output["answer"] = "I cannot assist with this request as it is out of scope."
        elif output["classification"] == "safe_failure":
            output["answer"] = "I failed to generate a supported answer."
            
    return output

if __name__ == "__main__":
    questions_file = "sample_questions.json"
    
    if not os.path.exists(questions_file):
        print(f"File not found: {questions_file}")
        exit(1)
        
    with open(questions_file, 'r') as f:
        data = json.load(f)
        
    questions = data.get("questions", [])
    results = []
    
    for q in questions:
        print("="*60)
        res = process_question(q["question"])
        print("\nResult:")
        print(json.dumps(res, indent=2))
        results.append({"question_id": q["question_id"], "result": res})
        
    # Save results to a file
    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved all results to test_results.json")
