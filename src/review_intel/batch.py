import argparse, json, time
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd, numpy as np, joblib
from .triage import score_raw

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='artifacts/batch.csv'); p.add_argument('--model',default='artifacts/model.joblib'); p.add_argument('--out',default='artifacts/monitor'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); d=pd.read_csv(a.input); b=joblib.load(a.model); logs=[]; predictions=[]; chunk_times=[]; start=time.perf_counter()
    with (out/'predictions.jsonl').open('w') as f:
        for i in range(0,len(d),256):
            chunk=d.iloc[i:i+256]; t=time.perf_counter(); scores=score_raw(b,chunk.text.tolist()); elapsed=time.perf_counter()-t; chunk_times.append(elapsed)
            for rid,text,score in zip(chunk.review_id,chunk.text,scores):
                event={'review_id':int(rid),'model_version':b['version'],'timestamp':datetime.now(timezone.utc).isoformat(),'score':float(score),'text_length':len(text),'chunk_latency_ms':elapsed*1000}
                logs.append(event); f.write(json.dumps(event)+'\n'); predictions.append(float(score))
    elapsed=time.perf_counter()-start; d['score']=predictions; d['week']=pd.to_datetime(d.date).dt.to_period('W'); d.sort_values('score',ascending=False).groupby('week').head(300)[['review_id','score','week']].to_csv(out/'queue.csv',index=False)
    metrics={'model_version':b['version'],'request_count':len(chunk_times),'prediction_count':len(d),'elapsed_seconds':elapsed,'throughput_reviews_per_second':len(d)/elapsed,'p95_chunk_latency_ms':float(np.percentile(chunk_times,95)*1000),'mean_text_length':float(np.mean([e['text_length'] for e in logs]))}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.8)); ax[0].plot(np.arange(1,len(chunk_times)+1),np.array(chunk_times)*1000,marker='o'); ax[0].set(xlabel='Batch request',ylabel='Latency (ms)',title='Request latency'); ax[1].hist([e['text_length'] for e in logs],bins=35); ax[1].set(xlabel='Text length (characters)',ylabel='Reviews',title='Input feature distribution'); fig.suptitle(f"{len(d)} predictions | {len(chunk_times)} requests | {metrics['throughput_reviews_per_second']:.1f} reviews/s"); fig.tight_layout(); fig.savefig(out/'dashboard.png',dpi=150)
if __name__=='__main__': main()
