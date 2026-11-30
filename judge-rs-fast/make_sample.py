"""Write the first N texts of a parquet file as JSONL {"text": ...} (sample input for the equivalence test)."""
import json, sys
sys.path.insert(0, '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1/deps')
import pyarrow.parquet as pq
src, n, skip = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
k = 0
for b in pq.ParquetFile(src).iter_batches(batch_size=2000, columns=['text']):
    for t in b.column('text').to_pylist():
        k += 1
        if k <= skip:
            continue
        sys.stdout.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
        if k - skip >= n:
            sys.exit()
