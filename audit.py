"""CPU audit. Usage: python audit.py archive.zip [oeq_test.json] --out audit
Requires pandas numpy scipy. Each completed resampling chunk is saved atomically.
"""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare,wilcoxon
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('archive',type=Path)
p.add_argument('source',type=Path,nargs='?')
p.add_argument('--out',type=Path,default=Path('audit'))
a=p.parse_args()
rev='5af34948a74c7b8807c476204a21149ffb00ea2c'
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,b):
 t=path.with_suffix('.tmp');t.write_bytes(b);t.replace(path)
a.out.mkdir(exist_ok=True,parents=True)
src=a.source or a.out/(rev+'.json')
if not src.exists() and not a.source:
 import urllib.request
 with urllib.request.urlopen('https://huggingface.co/datasets/ANR-MALADES/MediQAl/resolve/'+rev+'/oeq/test.json',timeout=120) as f:raw=f.read()
 assert len(raw.splitlines())==4969
 save(src,raw)
s=src.read_bytes()
z=zipfile.ZipFile(a.archive)
def read(name):return pd.read_csv(z.open('table/'+name+'.csv'),dtype={'id':str})
q=read('concept_expansions'); d=read('per_question_retrieval'); b=read('answers_per_question')
out=a.out/(sha(a.archive.read_bytes())[:12]+'_'+sha(s)[:12]+'_'+sha(Path(__file__).read_bytes())[:10])
out.mkdir(exist_ok=True)
df=pd.read_json(io.BytesIO(s),lines=True,dtype={'id':str})
ph=df[df.medical_subject=='Pharmacy'].copy()
def norm(t):return re.sub(r'\W','',str(t).lower())
def matches(x,y):return len(set(map(norm,x))&set(map(norm,y)))
assert q.id.is_unique
ids=set(q[q.split=='test'].id)
for data in (d,b):
 assert not data.duplicated(['system','id']).any()
 assert all(set(rows.id)==ids for _,rows in data.groupby('system'))
 assert (data['group']==data.id.map(q.set_index('id')['group'])).all()
bad=d[(d['precision@5']>0)&(d['recall@5']==0)]
bad.to_csv(out/'threshold_review.csv',index=False)
ph['question_sha256']=ph.question.map(lambda x:sha(x.encode()))
ph[['id','question_type','question_sha256']].to_csv(out/'source_manifest.csv',index=False)
systems=read('retrieval_metrics').system.tolist()
A=d.pivot(index='id',columns='system',values='ndcg@10')[systems]
F=friedmanchisquare(*A.T.values)
r={'source_sha256':sha(s),'archive_sha256':sha(a.archive.read_bytes()),'source_count':len(df),'source_pharmacy':len(ph),'source_types':ph.question_type.value_counts().to_dict(),'archive_split':q.split.value_counts().to_dict(),'archive_types':d.drop_duplicates('id').type.value_counts().to_dict(),'id_overlap':len(set(ph.id)&set(q.id)),'question_overlap':matches(ph.question,q.question),'reference_overlap':matches(ph.answer,b.reference),'flagged':len(bad),'retrieval_rows':len(d),'friedman':float(F.statistic),'groups':q[q.split=='test'].group.nunique()}
print(r);save(out/'summary.json',json.dumps(r,indent=2).encode())
# Paired question-level diagnostics, with identical archive groups resampled together for intervals.
delta=A.iloc[:,-1].to_numpy()[:,None]-A.iloc[:,:-1].to_numpy()
G=q.set_index('id').loc[A.index,'group']
tmp=pd.DataFrame(delta,index=A.index).groupby(G)
sums=tmp.sum().to_numpy(); sizes=tmp.size().to_numpy(); n=len(sizes)
blocks=[]
for j in range(40):
 f=out/('part%02d.npy'%j)
 if not f.exists():
  idx=np.random.default_rng(4200+j).integers(0,n,(250,n))
  v=sums[idx].sum(1)/sizes[idx].sum(1)[:,None]
  buf=io.BytesIO();np.save(buf,v);save(f,buf.getvalue())
 blocks.append(np.load(f))
lo,hi=np.percentile(np.vstack(blocks),[2.5,97.5],axis=0)
pv=np.array([wilcoxon(x,alternative='two-sided',zero_method='wilcox',method='approx').pvalue for x in delta.T])
i=pv.argsort();adj=np.empty_like(pv);adj[i]=np.minimum(1,np.maximum.accumulate(pv[i]*np.arange(len(i),0,-1)))
res=pd.DataFrame(dict(baseline=systems[:-1],mean=delta.mean(0),lo=lo,hi=hi,dz=delta.mean(0)/delta.std(0,ddof=1),p=pv,holm=adj))
print(res.to_string(index=False));res.to_csv(out/'paired.csv',index=False)
print('Descriptive archive audit only. Traceability and metric flags must be resolved before use.',out)
