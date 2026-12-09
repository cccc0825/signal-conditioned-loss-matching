"""Reconstruct archived pilot folds, test reassignments, and verify aggregate rankings."""
from experiment import np,sha,P,json,sys,csv,kernel
D=P('inputs');p=P(sys.argv[1]); t=dict(np.load(D/'MELFA_train.npz'))
v=dict(np.load(D/'MELFA_holdout.npz'))
assert sha(D/'MELFA_pilot_folds.json')=='e8cba0abe8db22d20e6d9ef03ccbe9209750a6fdb1365a1aaf40dd05d6b94b1d'
z=np.load(D/'MELFA_pilot.npz')
assert __debug__ and sha(D/'MELFA_holdout.npz')=='64502bdbd139fb15577e1f5f7b4a7392ada2ff3fd02572be39d6bd8f3cbb2a50'
pred=np.zeros_like(t['Y'])
for g,fold in enumerate(json.loads((D/'MELFA_pilot_folds.json').read_text())):
 pool=np.where(t['group']!=g)[0]
 ix=np.random.default_rng(7300+g).permutation(pool)[:256]
 held=np.where(t['group']==g)[0]
 assert np.array_equal(ix,fold['fit_indices']) and np.array_equal(held,fold['held_indices']) and not np.intersect1d(ix,held).size
 X,Y=[(t[k]-t[k][pool].mean(0))/t[k][pool].std(0) for k in ['X','Y']]
 coef=np.linalg.solve(kernel(X[ix],X[ix])+256e-4*np.eye(256),Y[ix])
 pred[held]=(kernel(X[held],X[ix])@coef)*t['Y'][pool].std(0)+t['Y'][pool].mean(0)
err=(((pred-t['Y'])/t['ys'])**2).mean(1)
assert np.max(abs(err-z['error']))<1e-9
print('7 pilot splits reproduced; largest squared-residual discrepancy',np.max(abs(err-z['error'])))
labels=np.load(D/'MELFA_target.npz')['bins']
e=z['error'];X=(t['X']-t['mu'])/t['sd'];K=kernel(X,X)
Y=(t['Y']-t['ym'])/t['ys'];H=K**2+(2*K/Y.shape[1])*(Y@Y.T)
rawids=np.load(p/'indices.npy');rawpred=np.load(p/'predictions.npy',mmap_mode='r')
for ai,arm in enumerate('GCW'):
 for j in [0,499,998]:
  gen=np.random.default_rng(83890001+j+(1000 if arm=='C' else 0))
  if arm=='C':
   b=np.concatenate([np.roll(labels[t['group']==i],gen.integers(sum(t['group']==i))) for i in range(7)])
  else: b=gen.permutation(labels)
  src=labels if arm=='W' else b
  weights=np.array([np.clip((e[src==i].sum()+32*e.mean())/((sum(src==i)+32)*e.mean()),.25,4.) for i in range(4)])[b]
  target=H@(weights/weights.sum())
  accum=np.zeros(len(H));selected=[]
  for i in range(256):
   obj=H.diagonal()/2+accum-(i+1)*target;obj[selected]=np.inf
   pick=obj.argmin();selected.append(pick);accum+=H[:,pick]
  assert np.array_equal(selected,rawids[ai,j])
  A=K[np.ix_(selected,selected)]+np.eye(256)*256e-4
  L=np.linalg.cholesky(A)
  coef=np.linalg.solve(L.T,np.linalg.solve(L,Y[selected]))
  P2=kernel((v['X']-t['mu'])/t['sd'],X[selected])@coef
  assert np.max(abs(P2-rawpred[ai,j]))<1e-9
 print(arm,'independent replay of first, middle and last trial OK')
rows=list(csv.DictReader((p/'metrics.csv').open()))
r0=float(rows[0]['nmse']);r1=float(rows[1]['nmse'])
a=json.loads((p/'summary.json').read_text())
for k in 'GCW':
 vals=[float(r['nmse']) for r in rows if r['arm']==k]
 assert len(vals)==999 and sum(z<=r0 for z in vals)==a[k]['control_le_real']
 print(k,'true beats',sum(z>r0 for z in vals),'mean',sum(vals)/len(vals),'old shuffle or better',sum(z<=r1 for z in vals))
print('checks complete')
