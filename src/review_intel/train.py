import argparse, json, time, subprocess, hashlib
from pathlib import Path
import joblib, numpy as np, yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from .dedup import load_reviews,deduplicate
from .triage import split,vectorizer,fit_text_model,weekly_queue,score_clean,score_raw

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/raw/amazon_fine_food/Reviews.csv'); p.add_argument('--config',default='config/config.yaml'); p.add_argument('--out',default='artifacts'); a=p.parse_args()
    start=time.perf_counter(); cfg=yaml.safe_load(Path(a.config).read_text()); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    path=Path(a.data)
    if not path.exists():
        import kagglehub
        path=Path(kagglehub.dataset_download('snap/amazon-fine-food-reviews',path='Reviews.csv'))
    print('Loading reviews...',flush=True)
    rv,checks=deduplicate(load_reviews(path,cfg['uid_salt'])); tr,va,te=split(rv,cfg)
    assert not set(tr)&set(va) and not set(tr)&set(te) and not set(va)&set(te)
    print(json.dumps(checks,indent=2),flush=True)
    print('Hashing and fitting original model...',flush=True)
    hv=vectorizer(cfg); Xtr=hv.transform(rv.text.values[tr]); Xva=hv.transform(rv.text.values[va]); Xte=hv.transform(rv.text.values[te]); y=rv.y.values
    t=time.perf_counter(); candidates={}; validation={}
    for alpha in cfg['alphas']:
        tf,m=fit_text_model(Xtr,y[tr],alpha,cfg); candidates[alpha]=(tf,m); validation[alpha]=float(average_precision_score(y[va],m.decision_function(tf.transform(Xva))))
    training_seconds=time.perf_counter()-t; alpha=max(validation,key=validation.get); tf,m=candidates[alpha]; scores=m.decision_function(tf.transform(Xte)); q=weekly_queue(rv,te,scores,cfg['replies_per_week'])
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): commit='uncommitted'
    bundle={'vectorizer':hv,'tfidf':tf,'model':m,'version':commit[:12]+'-'+hashlib.sha256(np.asarray(m.coef_).tobytes()).hexdigest()[:12]}
    joblib.dump(bundle,out/'model.joblib'); q.to_csv(out/'weekly.csv')
    # Real busiest test week, without star/votes/title as model inputs. Local only; never commit.
    weeks=rv.date.iloc[te].dt.to_period('W'); busiest=weeks.value_counts().idxmax(); batch=rv.iloc[te][weeks.to_numpy()==busiest][['review_id','date','text','text_html']].copy(); batch[['review_id','date','text_html']].rename(columns={'text_html':'text'}).to_csv(out/'batch.csv',index=False)
    parity=float(np.max(np.abs(score_clean(bundle,batch.text.tolist())-score_raw(bundle,batch.text_html.tolist()))))
    result={'commit':commit,'model_version':bundle['version'],'train':len(tr),'validation':len(va),'test':len(te),'alpha':alpha,'validation_auprc':validation,'auprc':float(average_precision_score(y[te],scores)),'roc_auc':float(roc_auc_score(y[te],scores)),'precision_at_300':float(q['precision@k'].mean()),'recall_at_300':float(q['recall@k'].mean()),'base_rate':float(y[te].mean()),'training_seconds':training_seconds,'pipeline_seconds':time.perf_counter()-start,'busiest_week_reviews':len(batch),'clean_text_parity_max_delta':parity,'data_checks':checks}
    (out/'results.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
