import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import SGDClassifier
from .dedup import clean_text

FEATURES = ('text',)

def split(rv,cfg):
    rng=np.random.default_rng(cfg['seed'])
    tr_pool=rv.index[(rv.date>=cfg['train_start']) & (rv.date<cfg['train_end'])].values
    tr=np.sort(rng.choice(tr_pool,min(cfg['n_train'],len(tr_pool)),replace=False))
    va=rv.index[(rv.date>=cfg['train_end']) & (rv.date<cfg['valid_end'])].values
    te=rv.index[(rv.date>=cfg['valid_end']) & (rv.date<cfg['test_end'])].values
    return tr,va,te

def vectorizer(cfg):
    return HashingVectorizer(ngram_range=(1,2),n_features=cfg['hash_features'],alternate_sign=False,norm=None,dtype=np.float32)

def fit_text_model(X,y,alpha,cfg):
    tf=TfidfTransformer(sublinear_tf=True).fit(X)
    m=SGDClassifier(loss='log_loss',alpha=alpha,max_iter=20,tol=None,random_state=cfg['seed'],n_jobs=cfg['n_jobs']).fit(tf.transform(X),y)
    return tf,m

def score_clean(bundle,texts):
    return bundle['model'].decision_function(bundle['tfidf'].transform(bundle['vectorizer'].transform(texts)))

def score_raw(bundle,texts):
    return score_clean(bundle,[clean_text(t) for t in texts])

def weekly_queue(rv,idx,scores,k):
    d=pd.DataFrame({'week':rv.date.values[idx],'y':rv.y.values[idx],'s':scores,'score':rv.score.values[idx]})
    d['week']=pd.to_datetime(d.week).dt.to_period('W')
    out=[]
    for wk,g in d.groupby('week'):
        top=g.nlargest(k,'s')
        out.append({'week':str(wk),'reviews':len(g),'unhappy':int(g.y.sum()),'precision@k':top.y.mean(),'recall@k':top.y.sum()/max(g.y.sum(),1)})
    return pd.DataFrame(out).set_index('week')
