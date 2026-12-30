"""Check the complete clean retrieval results against saved rankings and judgments, CPU only."""
from pathlib import Path
from collections import defaultdict
import sys,csv,json,math
root=Path(sys.argv[1]).resolve()
# Only load definitions. No models, corpus downloads or scoring jobs.
import ast
source=Path(__file__).with_name('engine.py').read_text()
tree=ast.parse(source)
env={'math':math}
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in ('rmetrics','label','rrf','rankmix'):
        exec(compile(ast.Module([node],type_ignores=[]),'engine.py','exec'),env)
metric=env['rmetrics']
assert env['rrf']([[0,1],[1,0]],[1,2])[0]==1
assert env['rankmix']([0,1],[1,0],0)==[0,1]
assert env['rankmix']([0,1],[1,0],1)==[1,0]
v=metric([0,1,2],{0:1,1:2,2:0,3:2})
assert v['precision@5']==.2 and v['recall@5']==.5 and v['mrr@10']==.5 and abs(v['f1@5']-2/7)<1e-10
assert metric([0],{0:0})['ndcg@10']==0
try:metric([0],{})
except AssertionError:pass
else:raise ValueError('Missing judgment was accepted')
def read(name):
    with (root/'results'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
split=read('split.csv')
assert not set(x['group'] for x in split if x['split']=='dev') & set(x['group'] for x in split if x['split']=='test')
for part in ['dev','test']:
    J=defaultdict(dict)
    for x in read(part+'_judgments.csv'):
        d=int(x['index']);assert d not in J[x['id']]
        J[x['id']][d]=int(x['grade'])
    ranks=json.loads((root/(part+'_rankings.json')).read_text())
    ids=ranks['ids'];assert set(ids)=={x['id'] for x in split if x['split']==part}
    r=read(part+'_per_question.csv')
    data={(x['id'],x['system']):x for x in r}
    assert len(data)==len(r)==len(ids)*len(ranks['rankings'])
    for system,lists in ranks['rankings'].items():
        assert len(lists)==len(ids)
        for key,ranking in zip(ids,lists):
            original=data[key,system]
            for k,v in metric(ranking,J[key]).items():
                assert abs(float(original[k])-v)<1e-10,(key,system,k)
    print(part,'verified',len(data),'score rows from',sum(map(len,J.values())),'grades')
print('Metric unit checks and ranking replay passed. This does not validate the judge.')
