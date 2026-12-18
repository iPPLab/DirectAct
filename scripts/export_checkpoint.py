"""Copy one bound checkpoint with byte verification; no remote publication."""
import _bootstrap
import argparse,hashlib,shutil
from pathlib import Path
from directact_common.registry import get,checkpoint
p=argparse.ArgumentParser();p.add_argument('identity');p.add_argument('--destination',required=True);a=p.parse_args()
src=checkpoint(get(a.identity));dst=Path(a.destination)
if dst.exists():raise FileExistsError(dst)
shutil.copytree(src,dst)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.digest()
for f in src.rglob('*'):
    if f.is_file() and digest(f)!=digest(dst/f.relative_to(src)):raise RuntimeError('Copy differs: '+str(f))
print('Verified local checkpoint copy:',dst)
