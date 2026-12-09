"""Verify all saved predictions and summarize controls for fixed, previously evaluated recordings."""
from pathlib import Path as P
import numpy as np
import sys,csv,json
p=P(sys.argv[1])
assert __debug__ and json.loads((p/'status.json').read_text())['status']=='complete'
rows=list(csv.reader((p/'metrics.csv').open()))
names=rows[0][3:7];data=rows[1:];assert len(data)==3002
tr=np.load('inputs/MELFA_train.npz');te=np.load('inputs/MELFA_holdout.npz')
assert names==te['names'].tolist()
y=(te['Y']-tr['ym'])/tr['ys']
ids=np.load(p/'indices.npy',mmap_mode='r')
raw=np.load(p/'predictions.npy',mmap_mode='r')
assert raw.shape==(3,999,1706,6) and ids.shape==(3,999,256)
assert np.all(np.diff(np.sort(ids,axis=2),axis=2)>0) and ids.min()>=0 and ids.max()<len(tr['X'])
def stat(r):
 return dict(mean=float(r.mean()),sd=float(r.std(ddof=1)),q025_median_q975=np.quantile(r,[.025,.5,.975]).tolist())
def audit(pred,table):
 sq=(pred-y)**2
 nm=np.stack([sq[:,te['group']==g].mean(axis=(1,2)) for g in range(4)],axis=1)
 rm=np.stack([np.sqrt((sq[:,te['group']==g]*tr['ys']**2).mean(axis=(1,2))) for g in range(4)],axis=1)
 assert np.isfinite(sq).all() and np.allclose(np.column_stack((nm.mean(1),nm,rm.mean(1),rm)),table,rtol=0,atol=1e-10)
def arr(r):return np.array([x[2:] for x in r],float)
for r in data[:5]:
 audit(np.load(p/(r[0]+'.npz'))['pred'][None,:,:],arr([r]))
base=arr(data[:1])[0];out={'record_order':names,'baseline':{r[0]:arr([r])[0].tolist() for r in data[:5]}}
for a,k in enumerate('GCW'):
 r=[v for v in data if v[0]==k]
 assert [int(x[1]) for x in r]==list(range(83890001+1000*(a==1),83891000+1000*(a==1)))
 table=arr(r)
 for j in range(0,len(r),25):audit(raw[a,j:j+25],table[j:j+25])
 v=table[:,0];d=table[:,1:5]-base[1:5];loo=(d.sum(axis=1)[:,None]-d)/3.
 out[k]=dict(n=len(v),nmse=stat(v),rmse_Nm=stat(table[:,5]),control_le_real=int((v<=base[0]).sum()),fraction_control_le_real=float((v<=base[0]).mean()),mean_delta_control_minus_real=float(v.mean()-base[0]),by_record_delta=d.mean(0).tolist(),leave_one_out_deltas=loo.mean(0).tolist(),distinct_dictionaries=len(np.unique(ids[a],axis=0)))
 print(k,out[k])
(p/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
