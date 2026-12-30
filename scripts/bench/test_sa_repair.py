"""Test sa_repair on small difficult texts against an independent exact suffix array.

    python3 scripts/bench/test_sa_repair.py SEED SECONDS

Texts: random, one byte, periodic, growing chat logs, shuffled copies, padding,
Fibonacci words, copies with small changes. Rows that share >= H bytes are
shuffled before every repair. Also checks that a wrong order outside the groups
is refused. Compiles the tool itself (optimised, and with bounds assertions).
"""
import sys,os,time,subprocess,json,random,tempfile,shutil
import numpy as np
seed=int(sys.argv[1]); secs=float(sys.argv[2]); here=os.path.dirname(os.path.abspath(__file__))
rng=np.random.default_rng(seed); R=random.Random(seed)
def true_sa(t):               # prefix doubling with numpy, independent of the tool
    n=len(t); r=t.astype(np.int64); k=1
    while True:
        s=np.full(n,-1,np.int64); s[:n-k]=r[k:] if k<n else 0
        o=np.lexsort((s,r)); a,b=r[o],s[o]
        r2=np.empty(n,np.int64); r2[o]=np.concatenate(([0],np.cumsum((a[1:]!=a[:-1])|(b[1:]!=b[:-1]))))
        r=r2; k*=2
        if r.max()==n-1: return o
def lcp_ties(t,sa,H):         # Kasai; True where neighbours share >=H
    n=len(t); T=t.tobytes(); rk=np.empty(n,np.int64); rk[sa]=np.arange(n); L=np.zeros(n,np.int64); h=0
    rk=rk.tolist(); s=sa.tolist()
    for i in range(n):
        if rk[i]==0: h=0; continue
        j=s[rk[i]-1]
        while i+h<n and j+h<n and T[i+h]==T[j+h]: h+=1
        L[rk[i]]=h
        if h: h-=1
    return L
def text():
    n=R.choice([2,5,60,400,3000,20000,60000]); kind=R.randrange(8); al=R.choice([1,2,4,26,255])
    base=lambda k: rng.integers(1,al+1,max(1,k)).astype(np.uint8)
    if kind==0: x=base(n)
    elif kind==1: x=np.full(n,32,np.uint8)
    elif kind==2: x=np.tile(base(R.randint(1,700)),n)[:n]
    elif kind==3:             # chat log: every document repeats the one before and adds to it
        doc=np.zeros(0,np.uint8); out=[]; tot=0
        while tot<n:
            doc=np.concatenate((doc,base(R.randint(1,600)))); out.append(doc); out.append(np.array([255],np.uint8)); tot+=len(doc)+1
            if len(doc)>n//3: doc=np.zeros(0,np.uint8)
        x=np.concatenate(out)
    elif kind==4:             # exact copies in a random order
        d=[base(R.randint(1,3000)) for _ in range(4)]; x=np.concatenate([d[R.randrange(4)] for _ in range(n//1500+2)])
    elif kind==5:             # runs of one byte between random parts
        x=np.concatenate([np.concatenate((np.full(R.randint(1,3500),R.choice([32,10,97]),np.uint8),base(R.randint(1,40)))) for _ in range(n//1800+1)])
    elif kind==6:             # Fibonacci word
        a,b=[1],[2,1]
        while len(b)<n: a,b=b,b+a
        x=np.array(b,np.uint8)
    else:                     # copies with a few changed bytes
        d=base(R.randint(200,5000)); o=[]
        for _ in range(n//len(d)+2):
            c=d.copy(); c[rng.integers(0,len(d),R.randint(0,2))]=7; o.append(c)
        x=np.concatenate(o)
    return kind,np.concatenate((x[:70000],np.zeros(1,np.uint8)))
def write(d,t,sa,wb):
    n=len(t); h=np.array([n*8],'<u8').tobytes()
    open(d+'/t','wb').write(h+t.tobytes()+b'\0'*(-n%8))
    b=sa.astype('<u8').view(np.uint8).reshape(n,8)[:,:wb].tobytes()
    open(d+'/s','wb').write(np.array([n*wb*8],'<u8').tobytes()+bytes([wb*8])+b+b'\0'*(-len(b)%8))
    open(d+'/b','wb').write(h+t[sa-1].tobytes()+b'\0'*(-n%8))
d=tempfile.mkdtemp(dir='/dev/shm')
cpp=here+'/../../infini-gram-mini/indexing/cpp/sa_repair.cpp'
for name,opt in (('new',['-O3']),('new_assert',['-O2','-D_GLIBCXX_ASSERTIONS'])):
    subprocess.run(['g++','-std=c++17',*opt,'-fopenmp',cpp,'-o',d+'/'+name],check=True)
t0=time.time(); N=0; neg=0; moved=0; kinds={}
try:
    while time.time()-t0<secs:
        kind,t=text(); sa=true_sa(t); L=lcp_ties(t,sa,1); wb=R.choice([3,4,5,8])
        for H in R.sample([1,2,7,31,32,33,64,100,255,1000],4):
            br=np.flatnonzero(np.concatenate((L<H,[True]))); br[0]=0; bad=sa.copy()
            for a,b in zip(br[:-1],br[1:]):
                if b-a>1: bad[a:b]=rng.permutation(bad[a:b])
            write(d,t,sa,wb); good=[open(d+f,'rb').read() for f in ('/s','/b')]
            stats=[]
            free=[i for i in range(1,len(sa)-2) if L[i]<H and L[i+1]<H and L[i+2]<H][:1] if len(t)>50 else []
            if free:
                i=free[0]; w=sa.copy(); w[i],w[i+1]=w[i+1],w[i]; write(d,t,w,wb)
                p=subprocess.run([d+'/new',d+'/t',d+'/s',d+'/b',str(H)],capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'2'})
                if p.returncode!=1 or 'still wrong' not in p.stderr: print('FAIL wrong order not noticed',kind,len(t),H,p.returncode); sys.exit(1)
                neg+=1
            for tool in ('new','new_assert'):
                write(d,t,bad,wb)
                p=subprocess.run([d+'/'+tool,d+'/t',d+'/s',d+'/b',str(H)],capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':R.choice(['1','3'])},timeout=100)
                ok=p.returncode==0 and [open(d+f,'rb').read() for f in ('/s','/b')]==good
                if not ok:
                    np.save(f'fail_{seed}_{N}.npy',t); print('FAIL',tool,'kind',kind,'n',len(t),'H',H,'wb',wb,p.returncode,p.stderr[-300:]); sys.exit(1)
                stats.append(json.loads(p.stdout))
            for k in ('groups','rows_in_groups','max_group_rows','groups_reordered','rows_moved'):
                v={s[k] for s in stats if k in s}
                if len(v)>1: print('FAIL count',k,v,'n',len(t),'H',H); sys.exit(1)
            N+=1; moved+=stats[0]['rows_moved']; kinds[kind]=kinds.get(kind,0)+1
    print('ok seed',seed,'cases',N,'refused wrong input',neg,'rows moved',moved,'by kind',dict(sorted(kinds.items())))
finally: shutil.rmtree(d)
