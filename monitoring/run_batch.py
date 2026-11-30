"""Run unchanged batch scorer, persist each prediction and publish last-job metrics."""
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
import psycopg

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)
out = Path('artifacts/monitor_stack')
out.mkdir(parents=True, exist_ok=True)
run_id = str(uuid.uuid4())
start = time.perf_counter()
subprocess.run([sys.executable, '-m', 'review_intel.batch', '--out', str(out)], check=True)
with (out / 'predictions.jsonl').open() as f:
    records = [json.loads(line) for line in f]
metrics = json.loads((out / 'metrics.json').read_text())
assert len(records) == metrics['prediction_count']
# A missing audit record is a batch failure. Do not publish a successful run if the transaction fails.
with psycopg.connect(os.environ['DATABASE_URL']) as conn:
    with conn.cursor() as cur:
        cur.executemany('INSERT INTO predictions (run_id,review_id,created_at,score,text_length,model_version) VALUES (%s,%s,%s,%s,%s,%s)',
            [(run_id,r['review_id'],r['timestamp'],r['score'],r['text_length'],r['model_version']) for r in records])
        cur.execute('SELECT count(*) FROM predictions WHERE run_id = %s', (run_id,))
        stored = cur.fetchone()[0]
        if stored != len(records):
            raise RuntimeError('Prediction audit count mismatch')
elapsed = time.perf_counter() - start
metrics.update(run_id=run_id, database_rows=stored, job_seconds=elapsed, job_throughput_reviews_per_second=stored/elapsed)
(out / 'job_results.json').write_text(json.dumps(metrics,indent=2))
# Gauges describe the last completed batch; no false cumulative counter semantics.
values = {'review_batch_requests':metrics['request_count'], 'review_batch_predictions':stored,
          'review_batch_p95_chunk_latency_seconds':metrics['p95_chunk_latency_ms']/1000,
          'review_batch_mean_text_length':metrics['mean_text_length'],
          'review_batch_scoring_throughput':metrics['throughput_reviews_per_second'],
          'review_batch_job_throughput':metrics['job_throughput_reviews_per_second'],
          'review_batch_job_seconds':elapsed, 'review_batch_last_success_timestamp_seconds':time.time()}
metrics_text = ''.join(f'# TYPE {name} gauge\n{name} {value}\n' for name,value in values.items())
tmp = out / 'metrics.prom.tmp'
tmp.write_text(metrics_text)
tmp.replace(out / 'metrics.prom')
logger.info('Stored %s predictions for run %s, model %s', stored,run_id,metrics['model_version'])
print(json.dumps(metrics,indent=2))
