import numpy as np,glob,os,re
D='/tmp/claude-0/-home-user-claude/a2c2f359-63aa-5c06-a173-74003b657340/scratchpad/uvvis_raw/Uv_vis_D1-D6/'
def load(f):
    L=open(f,encoding='latin-1').read().splitlines(); i=L.index('#DATA')
    a=np.array([[float(v) for v in l.split()] for l in L[i+1:] if l.strip()]); a=a[np.argsort(a[:,0])]; return a[:,0],a[:,1]
files=sorted(glob.glob(D+'*.asc'))
data={}
for f in files:
    n=os.path.basename(f).replace('.Sample.asc',''); s=n[:2]; data.setdefault(s,[]).append((n,)+load(f))
