# Hybrid RAG Benchmark Results

Evaluated on 16 golden queries (top_k=3).

| Mode | Recall@K | MRR | Citation Hit | Refusal Acc | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector` | 100.0% | 1.000 | 0.0% | 0.0% | 396.4 |
| `bm25` | 100.0% | 0.875 | 0.0% | 0.0% | 0.4 |
| `hybrid` | 100.0% | 1.000 | 0.0% | 0.0% | 377.7 |
