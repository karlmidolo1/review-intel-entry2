import re
import hashlib
from pathlib import Path
import pandas as pd

REQUIRED = {'Id','ProductId','UserId','ProfileName','HelpfulnessNumerator','HelpfulnessDenominator','Score','Time','Summary','Text'}

def clean_text(text):
    if not isinstance(text, str):
        raise ValueError('Text must be a string')
    return re.sub(r'(?:<[^>]+>|\s)+', ' ', text).strip()

def load_reviews(path, salt):
    import pyarrow.csv as pc
    df = pc.read_csv(path, parse_options=pc.ParseOptions(newlines_in_values=True)).to_pandas()
    if not REQUIRED.issubset(df.columns):
        raise ValueError(f'Missing columns: {REQUIRED - set(df.columns)}')
    if not df.Score.between(1,5).all() or df[['UserId','Text','Time']].isna().any().any():
        raise ValueError('Invalid stars or missing required inputs')
    df['uid'] = [hashlib.sha256((salt + u).encode()).hexdigest()[:12] for u in df.UserId]
    df = df.drop(columns=['UserId','ProfileName']).rename(columns={'Id':'review_id','ProductId':'product_id','HelpfulnessNumerator':'helpful_yes','HelpfulnessDenominator':'helpful_votes','Score':'score','Time':'date','Summary':'summary','Text':'text_html'})
    df['date'] = pd.to_datetime(df.date, unit='s')
    return df

def deduplicate(raw):
    raw = raw.sort_values(['date','review_id'],kind='stable').reset_index(drop=True)
    raw['rid'] = raw.groupby(['uid','text_html'],sort=False).ngroup()
    pages = raw[['review_id','product_id','rid','date','score']]
    rv = raw[~raw.rid.duplicated()].drop(columns=['uid']).reset_index(drop=True).copy()
    assert (rv.rid.values == rv.index.values).all()
    rv['n_pages'] = pages.groupby('rid').size().values
    # Same preprocessing expression as the notebook; shared with scoring.
    rv['text'] = rv.text_html.str.replace(r'(?:<[^>]+>|\s)+',' ',regex=True).str.strip()
    rv['y'] = (rv.score <= 2).astype(int)
    rv['year'] = rv.date.dt.year
    verdict = rv.summary.str.contains(r'\b(?:awful|terrible|horrible|worst)\b',case=False,regex=True,na=False)
    # Additional investigation: different raw HTML strings that become identical after cleaning.
    # This is not necessarily a duplicate; count as a candidate collision, not proof.
    extras = rv.groupby('text',sort=False).text_html.nunique().gt(1)
    checks = {'raw_rows':len(raw),'distinct_reviews':len(rv),'copy_rows':len(raw)-len(rv),
              'invalid_vote_counts':int(((raw.helpful_yes<0)|(raw.helpful_yes>raw.helpful_votes)).sum()),
              'same_page_repeats':int(pages.duplicated(['product_id','rid']).sum()),
              'conflicting_stars':int(pages.groupby('rid').score.nunique().gt(1).sum()),
              'html_line_breaks':int(rv.text_html.str.contains('<br',regex=False).sum()),
              'html_links':int(rv.text_html.str.contains('<a href',regex=False).sum()),
              'negative_verdict_titles':int(verdict.sum()),'negative_verdict_unhappy':int(rv.y[verdict].sum()),
              'three_star_count':int((rv.score==3).sum()),'five_star_count':int((rv.score==5).sum()),
              'midnight_count':int((raw.date==raw.date.dt.normalize()).sum()),
              'cleaned_text_collision_groups':int(extras.sum()),
              'votes_2006_count':int(rv.loc[rv.year==2006,'helpful_votes'].sum()),'reviews_2006_count':int((rv.year==2006).sum()),
              'votes_2012_count':int(rv.loc[rv.year==2012,'helpful_votes'].sum()),'reviews_2012_count':int((rv.year==2012).sum())}
    return rv,checks


def clean_batch(texts):
    return [clean_text(t) for t in texts]


def clean_batch(texts):
    return [clean_text(t) for t in texts]
