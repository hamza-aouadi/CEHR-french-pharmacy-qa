"""Optional rebuild of shareable numeric inputs from the exact original V3 archive."""
from pathlib import Path
import zipfile,sys,pandas as pd,hashlib,json
path=Path(sys.argv[1]);folder=Path(sys.argv[2]);folder.mkdir(exist_ok=True,parents=True)
ref=json.loads((Path(__file__).parent/'checks'/'source_comparison.json').read_text())
if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['archive_sha256']:raise ValueError('Expected original V3 ZIP')
with zipfile.ZipFile(path) as z:
    for name in ['per_question_retrieval','answers_per_question','concept_expansions','cost','robustness_noise','sensitivity_context_size','sensitivity_rerank_depth','selective_answering','judge_check']:
        d=pd.read_csv(z.open('table/'+name+'.csv'),float_precision='round_trip')
        if name=='answers_per_question':d=d[['system','id','group','judge_accuracy','faithfulness']]
        if name=='concept_expansions':d=d[['id','split','group']];name='split'
        d.to_csv(folder/(name+'.csv'),index=False)
