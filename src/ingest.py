import json
import os
import glob
from sentence_transformers import SentenceTransformer
import torch

class LocalRetriever:
    def __init__(self, kb_dir, cases_path, model_name="all-MiniLM-L6-v2"):
        self.kb_dir = kb_dir
        self.cases_path = cases_path
        self.model = SentenceTransformer(model_name)
        self.documents = []  # List of dicts: {"source_id": str, "passage": str}
        self.embeddings = None
        self._load_data()

    def _load_data(self):
        # Load KB
        for filepath in glob.glob(os.path.join(self.kb_dir, "*.md")):
            with open(filepath, 'r') as f:
                content = f.read()
                
            # Extract document_id from frontmatter
            doc_id = "unknown"
            lines = content.split('\n')
            for line in lines:
                if line.startswith("document_id:"):
                    doc_id = line.split(":")[1].strip()
                    break
            
            # Simple chunking: just use the whole document as one passage for small KBs
            # Or chunk by paragraphs. Given 8-10 short documents, whole doc is fine, but chunking is better.
            chunks = content.split('\n\n')
            for chunk in chunks:
                if chunk.strip() and not chunk.startswith('---'):
                    self.documents.append({
                        "source_id": doc_id,
                        "passage": chunk.strip()
                    })

        # Load cases
        if os.path.exists(self.cases_path):
            with open(self.cases_path, 'r') as f:
                cases_data = json.load(f)
                for case in cases_data.get("cases", []):
                    if case.get("status") == "superseded":
                        continue  # Skip superseded cases as instructed
                        
                    case_text = f"Case {case['case_id']}: {case['title']}\n"
                    case_text += "Symptoms: " + ", ".join(case.get("symptoms", [])) + "\n"
                    case_text += "Resolution: " + ", ".join(case.get("resolution", [])) + "\n"
                    if "important_limit" in case:
                        case_text += "Limit: " + case["important_limit"]
                        
                    self.documents.append({
                        "source_id": case['case_id'],
                        "passage": case_text.strip()
                    })
                    
        # Compute embeddings
        passages = [doc["passage"] for doc in self.documents]
        if passages:
            self.embeddings = self.model.encode(passages, convert_to_tensor=True)

    def retrieve(self, query, top_k=3):
        if self.embeddings is None or len(self.documents) == 0:
            return []
            
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        cos_scores = torch.nn.functional.cosine_similarity(query_embedding, self.embeddings)
        top_results = torch.topk(cos_scores, k=min(top_k, len(self.documents)))
        
        results = []
        for score, idx in zip(top_results[0], top_results[1]):
            results.append(self.documents[idx.item()])
            
        return results

if __name__ == "__main__":
    retriever = LocalRetriever("../knowledge_base", "../resolved_cases.json")
    print(f"Loaded {len(retriever.documents)} chunks.")
    res = retriever.retrieve("timezone change export failed")
    for r in res:
        print(f"[{r['source_id']}] {r['passage'][:100]}...")
