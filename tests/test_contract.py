import pandas as pd
import numpy as np
from review_intel.dedup import deduplicate, clean_text
from review_intel.triage import FEATURES,split,vectorizer,fit_text_model,score_raw,score_clean

def test_merge_before_split():
    d=pd.DataFrame({'review_id':[1,2,3], 'product_id':['a','b','c'],'uid':['u','u','v'],'text_html':['same','same','different'],'date':pd.to_datetime(['2011-01-01','2012-05-01','2012-05-01']),'score':[1,2,5],'summary':['x']*3,'helpful_yes':[0]*3,'helpful_votes':[0]*3})
    r,c=deduplicate(d); assert len(r)==2 and c['copy_rows']==1 and c['conflicting_stars']==1
    assert r.iloc[0].score==1
    cfg={'seed':3217,'train_start':'2010-01-01','train_end':'2012-01-02','valid_end':'2012-04-02','test_end':'2012-10-22','n_train':100000}
    tr,va,te=split(r,cfg); assert len(tr)==1 and len(te)==1 and not set(tr)&set(te)

def test_feature_whitelist_and_parity():
    assert FEATURES==('text',)
    cfg={'hash_features':1024,'seed':3217,'n_jobs':1}; hv=vectorizer(cfg); texts=['very bad','very good','awful food','great taste']; tf,m=fit_text_model(hv.transform(texts),[1,0,1,0],2e-6,cfg); b={'vectorizer':hv,'tfidf':tf,'model':m}
    np.testing.assert_allclose(score_raw(b,['very<br>bad']),score_clean(b,['very bad']))
    assert clean_text('  A<br> B  ')=='A B'
