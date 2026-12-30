"""CLI for V3 reporting, offline tests, preparation and new GPU experiments."""
from pathlib import Path
import sys,subprocess,argparse,importlib.util,hashlib,json
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',choices=['archive','prepare','smoke','pilot','full'],nargs='?',default='archive')
p.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/FQA_research/CEHR_package') if Path('/content').exists() else Path.cwd()/'CEHR_output')
p.add_argument('--source',type=Path,help='Exact local OEQ JSONL, if available')
p.add_argument('--no-install',action='store_true')
p.add_argument('--cap',type=int,help='Passage cap. The full protocol uses 60000')
a=p.parse_args()
if not __debug__:p.error('Do not use optimized Python, which disables integrity checks')
if str(a.root).startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
    p.error("Mount Google Drive first, or supply another --root")
a.root.mkdir(exist_ok=True,parents=True)
def call(*args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
if a.mode in ['pilot','full']:
    try:import torch
    except ImportError:sys.exit('Select a Colab GPU runtime with PyTorch installed.')
    if not torch.cuda.is_available():sys.exit('No CUDA GPU. Select a Colab GPU runtime. The archive and smoke commands work on CPU.')
    if not a.no_install:call('-m','pip','install','-q','-r',HERE/'requirements.txt')
elif not a.no_install:
    missing=[n for n in ['numpy','pandas','scipy','matplotlib'] if not importlib.util.find_spec(n)]
    if missing:call('-m','pip','install',*missing)
if a.mode=='archive':
    for k,v in json.loads((HERE/'checks'/'archive_sha256.json').read_text()).items():
        if hashlib.sha256((HERE/'archive'/k).read_bytes()).hexdigest()!=v:sys.exit('V3 input changed: '+k)
    dest=a.root/'V3_ARCHIVE_ONLY'
    call(HERE/'report.py',dest)
    print('V3 summaries, not new inference:',dest)
else:
    args=['--root',a.root,'--cap',a.cap if a.cap is not None else (2000 if a.mode=='pilot' else 60000)]
    if a.mode!='full':args.append('--'+a.mode)
    if a.source:args+=['--source',a.source.resolve()]
    call(HERE/'engine.py',*args)
