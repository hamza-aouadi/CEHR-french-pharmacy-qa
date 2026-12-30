"""Execute the trusted package directly as a Python ZIP or from its directory."""
from pathlib import Path
import sys,zipfile,tempfile,subprocess
def launch():
    source=Path(__file__).resolve().parent
    if source.is_file() and zipfile.is_zipfile(source):
        with tempfile.TemporaryDirectory(prefix='cehr_') as d:
            with zipfile.ZipFile(source) as z:z.extractall(d)
            return subprocess.call([sys.executable,'-u',str(Path(d)/'run.py'),*sys.argv[1:]])
    return subprocess.call([sys.executable,'-u',str(source/'run.py'),*sys.argv[1:]])
if __name__=='__main__':sys.exit(launch())
