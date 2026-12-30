"""One report definition for archived observations and independent runs."""
from pathlib import Path
import json,subprocess,sys,shutil
import pandas as pd,numpy as np
from scipy.stats import friedmanchisquare,wilcoxon
HERE=Path(__file__).resolve().parent
C='CEHR (proposed)'
SYS=['BM25','Multilingual-E5','BGE-M3','Hybrid-RRF','Hybrid+Rerank',C]
ABL=[C,'no BM25','no dense','no reranker','no concepts','placebo concepts']
def report(src,out,mode):
    src,out=Path(src),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    def read(k):return pd.read_csv(src/(k+'.csv'),dtype={'id':str},float_precision='round_trip')
    def put(k,d):d.to_csv(out/(k+'.csv'),index=False)
    q=read('split');d=read('per_question_retrieval');a=read('answers_per_question')
    test=q[q.split=='test'];ids=set(test.id);n=len(ids)
    assert q.id.is_unique and not set(test.group)&set(q[q.split=='dev'].group)
    for data,names in [(d,set(SYS+ABL)),(a,set(SYS+['No retrieval']))]:
        assert set(data.system)==names and not data.duplicated(['system','id']).any()
        assert all(set(x.id)==ids for _,x in data.groupby('system'))
        assert (data.group==data.id.map(q.set_index('id').group)).all()
    assert d.groupby('id').type.nunique().eq(1).all()
    assert a.judge_accuracy.isin([0,1]).all()
    assert a.loc[a.system!='No retrieval','faithfulness'].isin([0,1]).all()
    flags=d[(d['precision@5']>0)&(d['recall@5']==0)]
    put('threshold_flags',flags)
    if mode!='archive' and len(flags):raise ValueError('Inconsistent positive threshold')
    rows=[]
    for kind,counts in [('partition',q.split.value_counts()),('test type',d.drop_duplicates('id').type.value_counts())]:
        for k,v in counts.items():rows.append([kind,k,v,100*v/counts.sum()])
    put('Table2',pd.DataFrame(rows,columns=['basis','category','n','percent']))
    for i in [1,3,4]:shutil.copyfile(HERE/'checks'/f'Table{i}.csv',out/f'Table{i}.csv')
    M=d.groupby('system').mean(numeric_only=True)
    R=M.loc[SYS];A=a.groupby('system')[['judge_accuracy','faithfulness']].mean().loc[['No retrieval']+SYS]
    assert np.isfinite(M.to_numpy()).all()
    put('retrieval_metrics',R.reset_index());put('answer_metrics',A.reset_index())
    cols=['ndcg@10','mrr@10','map@10','recall@10','f1@5','err@10']
    put('Table5',R[cols].reset_index())
    ab=M.loc[ABL,cols[:-1]].copy();ab['delta']=R.loc[C,'ndcg@10']-ab['ndcg@10']
    put('Table6',ab.reset_index())
    X=d.pivot(index='id',columns='system',values='ndcg@10')[SYS]
    fr=friedmanchisquare(*X.T.values) if (X.nunique(axis=1)>1).any() else None
    delta=X.values[:,[-1]]-X.values[:,:-1]
    groups=test.set_index('id').loc[X.index,'group']
    g=pd.DataFrame(delta,index=X.index).groupby(groups)
    sums,sizes=g.sum().values,g.size().values
    draws=[]
    for j in range(40):
        ix=np.random.default_rng(4200+j).integers(len(sizes),size=(250,len(sizes)))
        draws.append(sums[ix].sum(1)/sizes[ix].sum(1)[:,None])
    lo,hi=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    pv=np.array([wilcoxon(x,zero_method='wilcox',method='approx',alternative='two-sided').pvalue if np.any(x) else 1. for x in delta.T])
    ix=pv.argsort();adj=np.empty_like(pv);adj[ix]=np.minimum(1,np.maximum.accumulate(pv[ix]*np.arange(5,0,-1)))
    sd=delta.std(0,ddof=1);dz=np.divide(delta.mean(0),sd,out=np.full(5,np.nan),where=sd>0)
    st=pd.DataFrame(dict(baseline=SYS[:-1],mean=delta.mean(0),lo=lo,hi=hi,dz=dz,p=pv,holm=adj))
    put('Table7',st)
    put('win_tie_loss',pd.DataFrame(dict(system=SYS[:-1],win=(delta>1e-9).sum(0),tie=(abs(delta)<=1e-9).sum(0),loss=(delta< -1e-9).sum(0))))
    err=d[d.system.isin(SYS)].merge(a,on=['id','system','group'],validate='one_to_one')
    put('error_analysis',err.groupby(['system','success@3','judge_accuracy']).size().div(n).reset_index(name='fraction'))
    noise=read('robustness_noise').set_index('system').loc[['BM25','BGE-M3','Hybrid+Rerank',C]]
    noise['clean_ndcg@10']=R['ndcg@10']
    noise['drop_percent']=100*(1-noise['noisy_ndcg@10']/noise['clean_ndcg@10'].replace(0,np.nan))
    put('Table8',noise[['clean_ndcg@10','noisy_ndcg@10','drop_percent']].reset_index())
    cost=read('cost').set_index('system').loc[SYS,['seconds_per_query']]
    cost['USD_per_1000']=cost.seconds_per_query*1000*.35/3600
    cost['ndcg@10']=R['ndcg@10'];put('Table9',cost.reset_index())
    for k in ['sensitivity_context_size','sensitivity_rerank_depth','selective_answering','judge_check']:put(k,read(k))
    info=dict(mode=mode,development=len(q)-n,test=n,groups=len(g),retrieval_rows=len(d),answer_rows=len(a),positive_precision_zero_recall=len(flags),friedman_chi2=float(fr.statistic) if fr else None,friedman_p=float(fr.pvalue) if fr else None,CEHR=R.loc[C,'ndcg@10'],accuracy=A.loc[C,'judge_accuracy'],faithfulness=A.loc[C,'faithfulness'])
    if mode=='archive':
        tests=[]
        def check(i,values,prec):
            target=pd.read_csv(HERE/'checks'/f'Table{i}.csv',dtype=str)
            for j,row in enumerate(values):
                for k,(v,p) in enumerate(zip(row,prec)):
                    t=target.iloc[j,k+1]
                    if t=='–':continue
                    if t.startswith('['):ok=np.allclose(v,np.fromstring(t[1:-1],sep=','),rtol=0,atol=.0000500001)
                    elif t.startswith('<'):ok=v<float(t[1:])
                    else:ok=abs(float(t)-v)<=.5*10**(-p)+1e-12
                    tests.append([i,target.iloc[j,0],target.columns[k+1],str(v),t,bool(ok)])
        check(5,R[cols].values,[4]*6);check(6,ab.values,[4]*6)
        check(7,[[r['mean'],[r.lo,r.hi],r.dz,r.holm] for _,r in st.iterrows()],[4,4,3,3])
        check(8,noise[['clean_ndcg@10','noisy_ndcg@10','drop_percent']].values,[4,4,2])
        check(9,cost.values,[3,4,4])
        put('paper_check',pd.DataFrame(tests,columns=['table','row','metric','computed','printed','within_rounding']))
        info.update(checked=len(tests),disagreements=sum(not r[-1] for r in tests),note='V3 stored observations. Timing, noisy scores, controls, coverage and sensitivity are archived summaries, not repeat measurements.')
    print(info,flush=True)
    subprocess.run([sys.executable,str(HERE/'figures.py'),str(out),str(out/'figures')],check=True)
    (out/'summary.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':report(HERE/'archive',sys.argv[1],'archive')
