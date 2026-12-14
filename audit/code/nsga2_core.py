import numpy as np
from dataclasses import dataclass
from pathlib import Path

@dataclass
class EvolutionResult:
    X: np.ndarray
    F: np.ndarray
    CV: np.ndarray
    history: list

def dominates(a,b):
    return np.all(a<=b) and np.any(a<b)

def nondominated_sort(F):
    n=len(F)
    if n==0: return []
    dom = (np.all(F[:,None,:] <= F[None,:,:], axis=2) & np.any(F[:,None,:] < F[None,:,:], axis=2))
    n_dom=dom.sum(axis=0).astype(int)
    fronts=[]
    current=np.where(n_dom==0)[0].tolist()
    remaining=n_dom.copy()
    while current:
        fronts.append(current)
        nxt=[]
        for p in current:
            dominated=np.where(dom[p])[0]
            remaining[dominated]-=1
        for q in np.where(remaining==0)[0].tolist():
            if q not in current and all(q not in f for f in fronts[:-1]): nxt.append(q)
        current=nxt
    return fronts

def crowding(F, front):
    m=F.shape[1]; d=np.zeros(len(front),float)
    if len(front)<=2:
        d[:]=np.inf; return d
    FF=F[front]
    for j in range(m):
        order=np.argsort(FF[:,j]); vals=FF[order,j]
        d[order[0]]=d[order[-1]]=np.inf
        span=vals[-1]-vals[0]
        if span>0:
            d[order[1:-1]] += (vals[2:]-vals[:-2])/span
    return d

def rank_crowding(F,CV):
    n=len(F); feas=CV<=1e-12; rank=np.full(n,10**9,dtype=int); cd=np.full(n,-np.inf,float)
    fi=np.where(feas)[0]
    if len(fi):
        fronts=nondominated_sort(F[fi])
        for r,fr in enumerate(fronts):
            ids=fi[np.array(fr,dtype=int)]; rank[ids]=r
            cd[ids]=crowding(F,ids.tolist())
    ii=np.where(~feas)[0]
    if len(ii):
        # Infeasible solutions are ordered only by total constraint violation.
        order=ii[np.argsort(CV[ii],kind='mergesort')]
        rank[order]=len(nondominated_sort(F[fi]))+np.arange(len(order)) if len(fi) else np.arange(len(order))
        cd[order]=0.0
    return rank,cd

def tournament(rank,cd,CV,rng):
    a=int(rng.integers(len(rank))); b=int(rng.integers(len(rank)))
    if CV[a]<CV[b]-1e-12: return a
    if CV[b]<CV[a]-1e-12: return b
    if rank[a]<rank[b]: return a
    if rank[b]<rank[a]: return b
    if cd[a]>cd[b]: return a
    return b

def sbx_pair(p1,p2,lo,hi,rng,eta,prob):
    c1=p1.copy(); c2=p2.copy()
    if rng.random()>prob: return c1,c2
    for j in range(len(p1)):
        if rng.random()>0.5 or abs(p1[j]-p2[j])<1e-14: continue
        x1=min(p1[j],p2[j]); x2=max(p1[j],p2[j])
        lb,ub=lo[j],hi[j]
        if x1<lb or x2>ub: continue
        r=rng.random(); beta=1+2*(x1-lb)/(x2-x1); alpha=2-beta**(-(eta+1))
        if r<=1/alpha: betaq=(r*alpha)**(1/(eta+1))
        else: betaq=(1/(2-r*alpha))**(1/(eta+1))
        q1=0.5*((x1+x2)-betaq*(x2-x1))
        beta=1+2*(ub-x2)/(x2-x1); alpha=2-beta**(-(eta+1))
        if r<=1/alpha: betaq=(r*alpha)**(1/(eta+1))
        else: betaq=(1/(2-r*alpha))**(1/(eta+1))
        q2=0.5*((x1+x2)+betaq*(x2-x1))
        q1=float(np.clip(q1,lb,ub)); q2=float(np.clip(q2,lb,ub))
        if p1[j]<=p2[j]: c1[j],c2[j]=q1,q2
        else: c1[j],c2[j]=q2,q1
    return c1,c2

def polynomial_mutation(x,lo,hi,rng,eta,p):
    y=x.copy()
    for j in range(len(y)):
        if rng.random()>p: continue
        if hi[j]<=lo[j]: continue
        delta1=(y[j]-lo[j])/(hi[j]-lo[j]); delta2=(hi[j]-y[j])/(hi[j]-lo[j]); r=rng.random(); mut_pow=1/(eta+1)
        if r<=0.5:
            xy=1-delta1; val=2*r+(1-2*r)*(xy**(eta+1)); deltaq=val**mut_pow-1
        else:
            xy=1-delta2; val=2*(1-r)+2*(r-0.5)*(xy**(eta+1)); deltaq=1-val**mut_pow
        y[j]=np.clip(y[j]+deltaq*(hi[j]-lo[j]),lo[j],hi[j])
    return y

def environmental_selection(X,F,CV,n):
    feas=CV<=1e-12
    fi=np.where(feas)[0]
    selected=[]
    if len(fi):
        fronts=nondominated_sort(F[fi])
        for fr in fronts:
            ids=fi[np.array(fr,dtype=int)]
            if len(selected)+len(ids)<=n:
                selected.extend(ids.tolist())
            else:
                cd=crowding(F,ids.tolist())
                order=np.argsort(-cd)
                need=n-len(selected)
                selected.extend(ids[order[:need]].tolist())
                return np.array(selected,dtype=int)
    # Fill remaining from infeasible, smallest violation first.
    ii=np.where(~feas)[0]
    if len(selected)<n and len(ii):
        order=ii[np.argsort(CV[ii],kind='mergesort')]
        selected.extend(order[:n-len(selected)].tolist())
    return np.array(selected[:n],dtype=int)

def run(problem, seed, pop_size=200, generations=300, crossover_prob=0.9, eta_c=15, eta_m=20, verbose=True):
    rng=np.random.default_rng(seed)
    n=problem.n_var; nc=problem.n_cont; ni=problem.n_int; nb=problem.n_bin
    lo,hi=problem.xl,problem.xu
    X=np.empty((pop_size,n),float)
    X[:,:nc]=rng.uniform(lo[:nc],hi[:nc],size=(pop_size,nc))
    X[:,nc:nc+ni]=rng.integers(lo[nc:nc+ni].astype(int),hi[nc:nc+ni].astype(int)+1,size=(pop_size,ni))
    X[:,nc+ni:]=rng.integers(0,2,size=(pop_size,nb))
    # Seed all-node and coverage-friendly solutions.
    X[0,nc+ni:]=1
    X[1,nc+ni:]=problem.greedy_seed()
    X=problem.repair(X)
    F,CV=problem.evaluate(X)
    hist=[]
    for gen in range(generations):
        rank,cd=rank_crowding(F,CV)
        children=[]
        while len(children)<pop_size:
            i=tournament(rank,cd,CV,rng); j=tournament(rank,cd,CV,rng)
            c1=X[i].copy(); c2=X[j].copy()
            # SBX continuous block.
            c1[:nc],c2[:nc]=sbx_pair(X[i,:nc],X[j,:nc],lo[:nc],hi[:nc],rng,eta_c,crossover_prob)
            # Integer genes: uniform crossover.
            for k in range(nc,nc+ni):
                if rng.random()<0.5: c1[k],c2[k]=X[j,k],X[i,k]
            # Binary genes: uniform crossover.
            mask=rng.random(nb)<0.5
            a=X[i,nc+ni:].copy(); b=X[j,nc+ni:].copy(); c1[nc+ni:]=np.where(mask,b,a); c2[nc+ni:]=np.where(mask,a,b)
            c1[:nc]=polynomial_mutation(c1[:nc],lo[:nc],hi[:nc],rng,eta_m,1/n)
            c2[:nc]=polynomial_mutation(c2[:nc],lo[:nc],hi[:nc],rng,eta_m,1/n)
            for child in [c1,c2]:
                for k in range(nc,nc+ni):
                    if rng.random()<1/n: child[k]=rng.integers(int(lo[k]),int(hi[k])+1)
                bitmask=rng.random(nb)<1/nb
                child[nc+ni:][bitmask]=1-child[nc+ni:][bitmask]
            children.extend([c1,c2])
        C=np.array(children[:pop_size])
        C=problem.repair(C); CF,CCV=problem.evaluate(C)
        Xall=np.vstack([X,C]); Fall=np.vstack([F,CF]); CVall=np.concatenate([CV,CCV])
        idx=environmental_selection(Xall,Fall,CVall,pop_size)
        X,F,CV=Xall[idx],Fall[idx],CVall[idx]
        feasible=CV<=1e-12
        hist.append({"generation":gen+1,"n_feasible":int(feasible.sum()),"best_f1":float(F[feasible,0].min()) if feasible.any() else np.nan,
                     "best_f2":float(F[feasible,1].min()) if feasible.any() else np.nan,
                     "best_f3":float(F[feasible,2].min()) if feasible.any() else np.nan,
                     "best_f4":float(F[feasible,3].min()) if feasible.any() else np.nan,
                     "min_cv":float(CV.min())})
        if verbose and ((gen+1)%25==0 or gen==0): print(f"seed={seed} gen={gen+1}/{generations} feasible={feasible.sum()} minCV={CV.min():.4g}")
    return EvolutionResult(X,F,CV,hist)
