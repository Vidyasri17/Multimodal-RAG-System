import time
import requests
import json
from typing import List, Dict, Any

class RAGEvaluator:
    def __init__(self, api_url: str = "http://localhost:8000"):
        self.api_url = api_url

    def evaluate_query(self, query: str, expected_source_type: str = None) -> Dict[str, Any]:
        """
        Evaluate a single query to measure retrieval latency and Hit Rate (HR).
        """
        print(f"Testing Query: '{query}'")
        start_time = time.time()
        
        try:
            response = requests.post(f"{self.api_url}/query", json={"query": query})
            response.raise_for_status()
            data = response.json()
            latency = time.time() - start_time
            
            # Simple retrieval metric: is the expected source type present?
            hit = False
            if 'sources' in data:
                hit = any(s['content_type'] == expected_source_type for s in data['sources'])
            
            return {
                "query": query,
                "latency_seconds": round(latency, 2),
                "hit_detected": hit if expected_source_type else "N/A",
                "answer_preview": data.get('answer', '')[:100] + "..."
            }
        except Exception as e:
            return {"query": query, "error": str(e)}

def run_suite():
    evaluator = RAGEvaluator()
    queries = [
        ("What are the annual sales trends according to the bar chart?", "image"),
        ("What is the market share distribution for Samsung?", "image"),
        ("Extract financial metrics for 2023 from the table.", "table"),
        ("What was the revenue increase for Company X?", "text")
    ]
    
    results = []
    for q, t in queries:
        res = evaluator.evaluate_query(q, t)
        results.append(res)
    
    # Calculate aggregate metrics
    avg_latency = sum(r['latency_seconds'] for r in results if 'latency_seconds' in r) / len(results)
    hits = sum(1 for r in results if r.get('hit_detected') is True)
    
    report = {
        "results": results,
        "aggregate_metrics": {
            "average_latency": f"{avg_latency:.2f}s",
            "hit_rate": f"{(hits / len(queries)) * 100:.1f}%"
        }
    }
    
    print("\n--- Evaluation Report ---")
    print(json.dumps(report, indent=2))
    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    # Ensure API is running before running the suite.
    # run_suite()
    print("Evaluation script initialized. Run run_suite() when the API is live.")
