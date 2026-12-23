"""POST-HOC, EXPLORATORY diagnosis of the scorer on Test A (advisor, 23 Dec 2026). $0, no API calls.

Run from the repo root. Uses the 24 non-text features (the advisor had no embedder), so numbers are
a proxy for the frozen 44-feature scorer. Reads test labels: allowed only after DEC-084.
"""
# ruff: noqa
import sys; sys.path.insert(0,'src')  # run from the repo root
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.scorer.features import *
from agentdoctor.scorer.features import run_features
rows=[]
for run in parse_who_when(directory=Path('data/raw/who_when')):
    for st,f in zip(run.steps,run_features(run)):
        rows.append(dict(run_id=run.run_id,idx=st.idx,framework=run.meta.framework,step_agent=st.agent or '',**f,
          y=int(run.label.step_valid and st.idx==run.label.step),step_valid=int(run.label.step_valid),is_multi_agent=1))
A=pd.DataFrame(rows); P='data/features/'
tr=pd.read_parquet(P+'v1_train.parquet'); va=pd.read_parquet(P+'v1_val.parquet')
def ok(d): d=d[d.step_valid==1]; return d[d.groupby('run_id').y.transform('sum')>0].reset_index(drop=True)
A,tr,va=ok(A),ok(tr),ok(va)
print('runs',A.run_id.nunique(),tr.run_id.nunique(),va.run_id.nunique(), A.groupby('framework').run_id.nunique().to_dict())
B=list(BASE_FEATURE_NAMES); LEN=['n_chars','n_lines','chars_over_run_median']
def grp(d): return d.groupby('run_id',sort=False).size().to_numpy()
def fit(t,v,F,n=500):
    m=lgb.LGBMRanker(objective='lambdarank',metric='ndcg',n_estimators=n,random_state=42,verbose=-1,num_leaves=31,learning_rate=.05,min_child_samples=30,n_jobs=2)
    m.fit(t[F],t.y,group=grp(t),eval_set=[(v[F],v.y)],eval_group=[grp(v)],eval_at=[3],callbacks=[lgb.early_stopping(50,verbose=False)]); return m
def hits(d,s):
    d=d.assign(s=s); r=d.groupby('run_id').s.rank(ascending=False,method='first'); q=d.assign(r=r)[d.y==1].set_index('run_id').r
    return q
def rep(name,d,s):
    q=hits(d,s); rng=np.random.default_rng(0); h=(q<=1).values; b=[h[rng.integers(0,len(h),len(h))].mean() for _ in range(2000)]
    print(f'{name:52s} n={len(q):4d} r@1 {100*h.mean():5.1f} [{100*np.quantile(b,.025):.1f},{100*np.quantile(b,.975):.1f}] r@3 {100*(q<=3).mean():5.1f}')
if __name__=='__main__':
    ns=A.groupby('run_id').size(); print('chance r@1 on A',(1/ns).mean()*100,'r@3',(np.minimum(3,ns)/ns).mean()*100)
    lk=['debate','dylan']
    print('train runs in leaky frameworks',tr[tr.framework.isin(lk)].run_id.nunique(),'val',va[va.framework.isin(lk)].run_id.nunique())
    for nm,F in(('24 base feats',B),('length only',LEN)):
        m=fit(tr,va,F); rep(nm+' | all train -> val',va,m.predict(va[F])); rep(nm+' | all train -> TestA',A,m.predict(A[F]))
        t,v=tr[~tr.framework.isin(lk)],va[~va.framework.isin(lk)]
        m=fit(t,v,F); rep(nm+' | NO LEAKY fw -> clean val',v,m.predict(v[F])); rep(nm+' | NO LEAKY fw -> TestA',A,m.predict(A[F]))
    F=B
    t,v=tr[tr.is_multi_agent==1],va[va.is_multi_agent==1]; m=fit(t,v,F); rep('multi-agent only -> TestA',A,m.predict(A[F]))
    t,v=tr[tr.framework=='magentic-one'],va[va.framework=='magentic-one']; m=fit(t,v,F)
    rep('magentic-one only -> its own val',v,m.predict(v[F])); H=A[A.framework=='magentic-one']; rep('magentic-one only -> TestA Magentic-One (natural)',H,m.predict(H[F]))
    N=[f for f in F if f not in POSITION_FEATURES]; m=fit(tr,va,N); rep('no position feats -> TestA',A,m.predict(A[N]))
    # leave one framework out
    for fw in ['smolagents','alfagent','mathchat','magentic-one','debate','macnet']:
        m=fit(tr[tr.framework!=fw],va[va.framework!=fw],F); v=va[va.framework==fw]; rep(f'held-out framework {fw} (still injected)',v,m.predict(v[F]))
    # ceiling: CV inside Test A (diagnostic only)
    from sklearn.model_selection import GroupKFold
    res=[]
    for seed in range(5):
        ids=A.run_id.unique(); np.random.default_rng(seed).shuffle(ids); f={r:i%5 for i,r in enumerate(ids)}; fo=A.run_id.map(f); s=np.zeros(len(A))
        for k in range(5):
            t=A[fo!=k]; m=lgb.LGBMRanker(objective='lambdarank',n_estimators=60,learning_rate=.05,num_leaves=7,min_child_samples=30,random_state=42,verbose=-1,n_jobs=2).fit(t[F],t.y,group=grp(t)); s[fo==k]=m.predict(A[fo==k][F])
        q=hits(A,s); res.append(((q<=1).mean()*100,(q<=3).mean()*100))
    print('CV trained on natural errors (5 repeats) r@1,r@3',np.mean(res,0).round(1),np.std(res,0).round(1))
    # signal direction: within-run percentile of guilty step
    print('\nwithin-run percentile of guilty step (50=no signal)')
    for f in ['n_chars','n_lines','n_numbers','n_negation','n_hedging','step_idx','agent_step_share']:
        o=[]
        for d in(va,A):
            pr=(d.groupby('run_id')[f].rank()-1)/(d.groupby('run_id')[f].transform('size')-1).clip(lower=1); o.append(100*pr[d.y==1].mean())
        print(f'{f:18s} val {o[0]:5.1f}   TestA {o[1]:5.1f}')
    for n,d in(('val',va),('TestA',A)): 
        print(n,'guilty is longest step %.1f'%(100*(hits(d,d.n_chars)<=1).mean()),'| shortest %.1f'%(100*(hits(d,-d.n_chars)<=1).mean()),'| tool_call share %.2f'%d.is_tool_call.mean(),'median chars guilty/other',d[d.y==1].n_chars.median(),d[d.y==0].n_chars.median())

qs={}
for run in parse_who_when(directory=Path('data/raw/who_when')): qs[run.run_id]=run.task.question.strip().lower()
A['q']=A.run_id.map(qs); print('unique questions',A.q.nunique(),'of',A.run_id.nunique())
AG,HC=A[A.framework=='captainagent'].reset_index(drop=True),A[A.framework=='magentic-one'].reset_index(drop=True)
def mk(): return lgb.LGBMRanker(objective='lambdarank',n_estimators=60,learning_rate=.05,num_leaves=7,min_child_samples=30,random_state=42,verbose=-1,n_jobs=2)
def cv(D,F,extra=None,R=10):
    out=[]
    for seed in range(R):
        ids=D.q.unique().copy(); np.random.default_rng(seed).shuffle(ids); f={r:i%5 for i,r in enumerate(ids)}; fo=D.q.map(f); s=np.zeros(len(D))
        for k in range(5):
            t=D[fo!=k]
            if extra is not None: t=pd.concat([t,extra])
            s[fo==k]=mk().fit(t[F],t.y,group=grp(t)).predict(D[fo==k][F])
        q=hits(D,s); fr=D.groupby('run_id').framework.first().reindex(q.index)
        out.append([(q<=1).mean(),(q<=3).mean(),*[(q[fr==x]<=1).mean() for x in('captainagent','magentic-one')]])
    return (100*np.array(out)).mean(0).round(1),(100*np.array(out)).std(0).round(1)
POS=list(POSITION_FEATURES); NP=[f for f in B if f not in POS]
for n,F in (('all 24',B),('position only',POS),('no position',NP),('length only',LEN)): print('grouped-by-question CV',n,'[r@1,r@3,AG r@1,HC r@1]',*cv(A,F))
for n,d in(('AG',AG),('HC',HC)):
    c=d.groupby('run_id').size(); print(n,'chance r@1 %.1f r@3 %.1f'%(100*(1/c).mean(),100*(np.minimum(3,c)/c).mean()),'| first step %.1f'%(100*(d[d.y==1].idx==1).mean()),'| longest %.1f'%(100*(hits(d,d.n_chars)<=1).mean()),'median steps',c.median())
    m=fit(tr,va,B); rep('injected-trained -> '+n,d,m.predict(d[B]))
m=mk().fit(AG[B],AG.y,group=grp(AG)); rep('natural AG-trained -> HC',HC,m.predict(HC[B]))
m=mk().fit(HC[B],HC.y,group=grp(HC)); rep('natural HC-trained -> AG',AG,m.predict(AG[B]))
print('injected train + natural train CV',*cv(A,B,extra=tr[B+['y','run_id','framework']],R=3))
mo=va[va.framework=='magentic-one']
for n,d in(('Magentic-One INJECTED val',mo),('Magentic-One NATURAL',HC)):
    g=d[d.y==1]; c=d.groupby('run_id').size(); print(n,'median steps',c.median(),'guilty rel pos %.2f'%g.rel_pos.median(),'last step %.0f%%'%(100*g.is_last.mean()),'median chars guilty/other',g.n_chars.median(),d[d.y==0].n_chars.median(),'toolcall %.2f'%d.is_tool_call.mean())
    print('  guilty agents',g.step_agent.value_counts(normalize=True).head(4).round(2).to_dict())

def vis(d,s):
    o=[];sh=[]
    for r,g in d.assign(s=s).groupby('run_id'):
        n=len(g);k=min(n,max(2,int(np.ceil(.1*n)))); top=g.sort_values('s',ascending=False,kind='stable').idx.head(k); keep={g.idx.min(),g.idx.max()}
        for a in top: keep|={a-1,a,a+1}
        keep&=set(g.idx); o.append((g.framework.iloc[0],g[g.y==1].idx.iloc[0] in keep)); sh.append(len(keep)/n)
    x=pd.DataFrame(o,columns=['fw','v']); return round(100*x.v.mean(),1),(100*x.groupby('fw').v.mean()).round(1).to_dict() if x.fw.nunique()<3 else '',round(100*np.mean(sh),1)
print('=====')
m=fit(tr,va,B); print('VIEW val [visible%, by fw, %steps kept]',*vis(va,m.predict(va[B]))); print('VIEW TestA injected scorer',*vis(A,m.predict(A[B])))
rng=np.random.default_rng(0); print('VIEW TestA random',np.mean([vis(A,rng.random(len(A)))[0] for _ in range(20)]).round(1))
o=[]
for seed in range(5):
    ids=A.q.unique().copy(); np.random.default_rng(seed).shuffle(ids); f={r:i%5 for i,r in enumerate(ids)}; fo=A.q.map(f); s=np.zeros(len(A))
    for k in range(5): t=A[fo!=k]; s[fo==k]=mk().fit(t[B],t.y,group=grp(t)).predict(A[fo==k][B])
    r=vis(A,s); o.append((r[0],r[2],*r[1].values()))
print('VIEW TestA natural-trained CV [visible, kept, AG, HC]',np.mean(o,0).round(1))
