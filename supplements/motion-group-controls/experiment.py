"""Post-review, fixed-setting MELFA control study. Run from this directory."""
import os
for k in ['VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse, time, datetime, sys, json, resource, itertools, platform, hashlib, csv, traceback
from pathlib import Path as P
import numpy as np
def sha(path): return hashlib.sha256(P(path).read_bytes()).hexdigest()
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(f,x): f.write_text(json.dumps(x,indent=2,allow_nan=False))
def kernel(a,b):
    # Squared Euclidean distance, accumulated in column order.
    d=np.zeros((len(a),len(b)))
    for j in range(a.shape[1]): d+=(a[:,None,j]-b[None,:,j])**2
    return np.exp(-.5*d/(a.shape[1]*4**2))
def fit_weights(b):
    n=np.bincount(b,minlength=4)
    means=(np.bincount(b,weights=e,minlength=4)+32*e.mean())/(n+32)
    target=n/len(b)*np.clip(means/e.mean(),.25,4.)
    return (target/target.sum())[b]/n[b]
def select(w):
    mu=H@(w/w.sum())
    total=np.zeros(n);d=H.diagonal().copy(); idx=[]
    for t in range(256):
        j=int(np.argmin(d-2*(t+1)*mu+2*total))
        idx.append(j);d[j]=np.inf;total+=H[j]
    assert len(set(idx))==256
    return np.array(idx)
def control(arm,seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    if arm=='C':
        b=bins.copy()
        for mask in groups:
            b[mask]=np.roll(bins[mask],int(rng.integers(len(mask))))
            assert np.array_equal(np.bincount(b[mask]),np.bincount(bins[mask]))
    else:
        p=rng.permutation(n)
        if arm=='W':return w0[p]
        b=bins[p]
    assert np.array_equal(np.bincount(b),np.bincount(bins))
    return fit_weights(b)
def evaluate(w):
    idx=select(w)
    A=K[np.ix_(idx,idx)]+np.eye(256)*.0256
    coeff=np.linalg.solve(A,Y[idx])
    pred=T[idx].T@coeff
    err=(pred-U)**2
    assert np.isfinite(err).all()
    nm=[float(err[m].mean()) for m in masks]
    rm=[float(np.sqrt((err[m]*tr['ys']**2).mean())) for m in masks]
    return idx,pred,[np.mean(nm),*nm,np.mean(rm),*rm]
def execute():
    global tr,bins,w0,K,H,T,Y,U,e,masks,groups,n
    assert __debug__
    for name,info in json.loads(P('inputs.json').read_text()).items():
        assert sha(D/name)==info['sha256'],name
    assert sha('PLAN.md')==P('PLAN.sha256').read_text().split()[0]
    tr=dict(np.load(D/'MELFA_train.npz'));te=dict(np.load(D/'MELFA_holdout.npz'))
    c=json.loads((D/'final_method_choices.json').read_text())['MELFA']
    assert c['kind']=='joint' and c['power']==1 and c['predictor']['scale']==4 and c['predictor']['lambda_mean']==1e-4
    X=(tr['X']-tr['mu'])/tr['sd'];Y=(tr['Y']-tr['ym'])/tr['ys']
    V=(te['X']-tr['mu'])/tr['sd'];U=(te['Y']-tr['ym'])/tr['ys']
    n=len(X);assert n==3531 and len(V)==1706
    assert set(tr['names']).isdisjoint(te['names'])
    assert not set(map(tuple,X)).intersection(map(tuple,V))
    groups=[np.where(tr['group']==j)[0] for j in range(7)]
    masks=[te['group']==j for j in range(4)]
    assert sum(map(len,groups))==n and sum(m.sum() for m in masks)==len(V)
    e=np.load(D/'MELFA_pilot.npz')['error']
    bins=(tr['Z']>c['cut']).astype(int)@np.array([1,2])
    w0=fit_weights(bins)
    old=np.load(D/'MELFA_target.npz')
    assert np.array_equal(bins,old['bins']) and np.allclose(w0,old['weights'],rtol=0,atol=1e-15)
    assert np.array_equal(old['error'],e) and np.allclose(np.median(tr['Z'],0),c['cut'])
    for p in itertools.permutations(range(4)):
        assert np.allclose(fit_weights(np.array(p)[bins]),w0,rtol=0,atol=1e-15)
    K=kernel(X,X);T=kernel(X,V);H=K*K+2/Y.shape[1]*K*(Y@Y.T)
    # Matching uses rows of a symmetric loss kernel. Uniform weights match ordinary centering.
    models={'signal_task':(w0,.22887395876616196),'random_bins':(control('G',7341),.23000941470987277),
            'centered':(np.ones(n),.255419686485309),
            'residual_only':(np.clip(e/e.mean(),.25,4.),.23251914092792567),
            'signal_static':(1.+bins,.2307798544943646)}
    names=te['names'].tolist()
    save(out/'design.json',dict(records=names,train_records=tr['names'].tolist(),rows=[int(m.sum()) for m in masks],bin_counts=np.bincount(bins).tolist(),renamings_checked=24))
    with (out/'metrics.csv').open('x',newline='') as f:
        writer=csv.writer(f);writer.writerow(['arm','seed','nmse',*names,'rmse_Nm',*['Nm_'+k for k in names]])
        for tag,(w,ref) in models.items():
            idx,pred,row=evaluate(w)
            orig=np.load(D/(tag+'_0.npy'))
            print(tag,row[0],int((idx==orig).sum()),flush=True)
            assert np.array_equal(idx,orig) and abs(row[0]-ref)<1e-10
            np.savez(out/(tag+'.npz'),indices=idx,pred=pred,weights=w)
            writer.writerow([tag,7341 if tag=='random_bins' else 0,*row])
        if args.smoke:return
        raw=np.lib.format.open_memmap(out/'predictions.npy',mode='w+',dtype='float64',shape=(3,999,len(V),6))
        indices=np.lib.format.open_memmap(out/'indices.npy',mode='w+',dtype='int32',shape=(3,999,256))
        for a,arm in enumerate('GCW'):
            for j in range(999):
                assert time.monotonic()-start<1800
                seed=(83891001 if arm=='C' else 83890001)+j
                w=control(arm,seed)
                idx,pred,row=evaluate(w)
                raw[a,j]=pred;indices[a,j]=idx
                writer.writerow([arm,seed,*row])
                if (j+1)%100==0 or j==998:
                    f.flush();indices.flush();raw.flush()
                    print(now(),arm,j+1,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();D=P('inputs');out=P(args.output);out.mkdir()
    start=time.monotonic()
    info=dict(start=now(),python=sys.version,numpy=np.__version__,platform=platform.platform(),command=sys.argv,plan=sha('PLAN.md'),code=sha(__file__),manifest=sha('inputs.json'),status='running')
    save(out/'status.json',info)
    try:
        execute();info['status']='complete'
    except BaseException:
        info['status']='failed';info['error']=traceback.format_exc();raise
    finally:
        info.update(end=now(),seconds=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(out/'status.json',info)
