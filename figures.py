import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as plt, numpy as np,glob,pandas as pd
for f in glob.glob('fonts/*.ttf'):m.font_manager.fontManager.addfont(f)
if not any(x.name=='Times New Roman' for x in m.font_manager.fontManager.ttflist):
 plt.rcParams['font.family']='DejaVu Serif'
plt.rcParams.update({'font.family':next((n for n in ['Times New Roman','Liberation Serif','DejaVu Serif'] if n in {x.name for x in m.font_manager.fontManager.ttflist}),'serif'),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False,'legend.handlelength':1.35,'legend.handletextpad':.4,'legend.columnspacing':1,'lines.markersize':4,'legend.borderpad':0,'legend.labelspacing':.2})
from pathlib import Path
import sys
src,dest=map(Path,sys.argv[1:])
dest.mkdir(exist_ok=True,parents=True)
def read(n):return pd.read_csv(src/(n+'.csv'))
w=171/25.4
def save(i):f.savefig(dest/f'Fig{i}.png',dpi=350);f.savefig(dest/f'Fig{i}.pdf');plt.close(f)
def panels(h=1.92,base=.24,top=.84):
 global f,a,b
 f,(a,b)=plt.subplots(1,2,figsize=(w,h));f.subplots_adjust(left=.069,right=.975,top=top,bottom=base,wspace=.24)
 for ax in [a,b]:ax.grid(axis='y',color='#d9dfe5',lw=.55);ax.set_axisbelow(True)
def label(ax,x,y,t,l):ax.set_xticks(x);ax.set_yticks(y);ax.set_title(t,size=10,pad=3,weight='bold');ax.set_xlabel(l,labelpad=0)
c='#006c64';g='#98460d';blue='#2a5891'
f=plt.figure(figsize=(w,2.02));a=f.add_axes([0,0,1,1]);a.axis('off')
for j,(title,t,u) in enumerate([('1. Enrichment','French question\n+ clinical case','Qwen2.5-7B-Instruct\n5–10 concepts'),('2. Query views','Full view\nQuestion, case\nand concepts','Short view\nQuestion and\nconcepts'),('3. Retrieval','BM25 and BGE-M3\nfor each view\nTop 100 per list','Weighted reciprocal\nrank fusion\nFour lists, k = 60'),('4. Reranking','Top 50 passages\nBGE reranker\nwith short view','Blend ranks\nTop 3 passages for\nanswer generation')]):
 x=j*.25+.125
 a.text(x,.93,title,weight='bold',ha='center',va='center')
 for y,txt in [(.692,t),(.304,u)]:
  a.add_patch(plt.Rectangle((x-.111,y-.17),.222,.34,fc=['#fff3d8','#eaf2fb','#f2edf8','#e4f5ef'][j],ec='#425666',lw=.7))
  a.text(x,y,txt,ha='center',va='center',linespacing=1.01)
 def arr(x,y,X,Y):a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,mutation_scale=7,lw=.8,color='#263b49'))
 if j!=1:arr(x,.52,x,.478)
 if j==0:
  arr(x+.111,.304,x+.139,.304);a.plot([x+.124,x+.124],[.304,.692],color='#263b49',lw=.8);arr(x+.124,.692,x+.139,.692)
 if j==1:
  arr(x+.111,.692,x+.139,.692);a.plot([x+.111,x+.124,x+.124],[.304,.304,.692],color='#263b49',lw=.8)
 if j==2:
  a.plot([x+.111,x+.124,x+.124],[.304,.304,.692],color='#263b49',lw=.8);arr(x+.124,.692,x+.139,.692)
a.set(xlim=(0,1),ylim=(0,1));a.text(.5,.049,'Development nDCG@10 selects the four fusion weights and the rank blending coefficient.',ha='center',va='center')
save(1)
panels(2.12,.35,.865)
names=['BM25','E5','BGE-M3','Hybrid-RRF','Hybrid+Rerank','CEHR']
for ax,met,x,y in [(a,'recall',[1,3,5,10],[0,.2,.4,.6,.8]),(b,'f1',[3,5,10],[.1,.2,.3,.4])]:
 for i,r in read('retrieval_metrics').iterrows():ax.plot(x,[r[met+'@'+str(k)] for k in x],marker='os^DvP'[i],color=['#516070',blue,'#0098aa','#7845bb',g,c][i],label=names[i],lw=1.3)
 label(ax,x,y,'Recall' if ax==a else 'F1','Rank cutoff')
f.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=6,borderaxespad=.1)
save(2)
f,a=plt.subplots(figsize=(w,1.77));f.subplots_adjust(left=.065,bottom=.245,top=.81,right=.99)
r=read('answer_metrics');x=np.arange(7)
for dx,k,col,n in [(-.17,'judge_accuracy',c,'Judge accuracy'),(.17,'faithfulness','#94b5d3','Faithfulness')]:
 bars=a.bar(x+dx,r[k],.33,color=col,label=n);a.bar_label(bars,labels=['' if np.isnan(i) else f'{i:.3f}' for i in r[k]],padding=1)
a.set_xticks(x,['No retrieval']+names);a.set(ylim=(0,1.13),xlim=(-.5,6.5),yticks=[0,.5,1]);a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,borderaxespad=0)
f.text(.5,.02,'Faithfulness is undefined without retrieved evidence.',ha='center')
save(3)
panels(1.98,.245,.855)
r=read('sensitivity_rerank_depth')
for k,col,mk,n in [('ndcg@10',c,'o-','nDCG@10'),('mrr@10',blue,'s--','MRR@10')]:a.plot(r.depth,r[k],mk,color=col,label=n)
label(a,r.depth,[.52,.56,.60],'Retrieval score','Reranking depth');a.legend(loc='lower right')
for i,(n,r) in enumerate(read('sensitivity_context_size').groupby('system')):b.plot(r.passages,100*r.accuracy,['o-','s--'][i],color=[c,g][i],label=n.split()[0])
label(b,[1,3,5],[45,50,55,60,65],'Answer accuracy (%)','Context passages');b.set_ylim(45,66);b.legend(loc='center',bbox_to_anchor=(.54,.504),ncol=2)
save(4)
panels(2.05,.235,.86);r=read('selective_answering');x=r.coverage*100
a.plot(x,100*r.accuracy,'o-',color=c,label='Judge accuracy');a.plot(x,100*r['success@3'],'s--',color=blue,label='Success@3');a.legend(loc='lower left')
b.plot(x,100*(1-r.accuracy),'D-',color=g);b.axhline(38.27,ls=':',color='gray');b.text(12,31,'Full coverage 38.3%')
for ax,y,t in [(a,[60,80,100],'Selective answering (%)'),(b,[0,10,20,30,40],'Error risk (%)')]:label(ax,[10,30,50,70,100],y,t,'Coverage (%)')
a.set_ylim(53,104);b.set_ylim(0,42);save(5)
