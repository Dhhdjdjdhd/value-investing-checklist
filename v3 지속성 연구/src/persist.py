import sys, numpy as np, pandas as pd
from pathlib import Path
H=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(H.parent/'체크리스트 검증'/'src'))
from checklist import grade
from fundamentals import DATA
EXP=dict(roic_med5=1,roic_min5=1,roa_med5=1,opm=1,opm_cv=-1,opm_trend=1,rev_cagr5=1,op_drops5=-1,roiic=1,fcf_ratio=1,ltd_ni=-1,dilution=-1,ic_assets=1,capex_rev=-1,size=1)
def build():
    a=pd.read_parquet(DATA/'panel'/'annual_first.parquet').sort_values(['cik','cy'])
    a['grade']=grade(a)[0].values
    a['R']=a.roic.where(~((a.ic<=0)&(a.nopat>0)),1.0)   # 자본 음수+이익 = 통과
    nm=a.name.fillna('').str.upper() if not callable(a.name) else a['name'].fillna('').str.upper()
    a=a[~nm.str.contains(r'\bTRUST\b|\bETF\b|\bFUND\b')]
    F=[]
    for cik,g in a.groupby('cik'):
        g=g.drop_duplicates('cy').set_index('cy'); g=g.reindex(range(g.index.min(),g.index.max()+1))
        o=pd.DataFrame(index=g.index); w=lambda s:s.rolling(5,min_periods=4)
        m=g.op/g.rev.where(g.rev>0); roa=g.nopat/g.assets
        o['roic_med5']=w(g.R).median(); o['roic_min5']=w(g.R).min(); o['roa_med5']=w(roa).median()
        o['opm']=m; o['opm_cv']=w(m).std()/w(m).mean().abs(); o['opm_trend']=m-m.shift(4)
        r=g.rev/g.rev.shift(5); o['rev_cagr5']=r.where(r>0)**.2-1
        d=(g.op<g.op.shift(1)).astype(float).where(g.op.shift(1).notna()); o['op_drops5']=d.rolling(5,min_periods=3).mean()
        den=g.ic-g.ic.shift(4)+g.buyback.fillna(0).rolling(4).sum()
        o['roiic']=((g.nopat-g.nopat.shift(4))/den).where(den>0.02*g.assets)
        o['fcf_ratio']=g.fcf_ratio; o['ltd_ni']=g.ltd_ni; o['dilution']=g.dilution; o['ic_assets']=g.ic/g.assets
        o['capex_rev']=g.capex/g.rev; o['size']=np.log(g.rev.where(g.rev>0))
        fut=pd.concat([g.R.shift(-k) for k in(3,4,5)],axis=1); fo=pd.concat([g.op.shift(-k) for k in(3,4,5)],axis=1)
        po=pd.concat([g.op.shift(k) for k in(0,1,2)],axis=1).mean(axis=1)
        ok=g.R.shift(-5).notna()&g.op.shift(-5).notna()&(fut.notna().sum(axis=1)>=2)&po.notna()
        o['A']=(fut.median(axis=1)>=.15).astype(float).where(ok); o['B']=(fo.mean(axis=1)>=1.25*po).astype(float).where(ok)
        o['Y']=o.A*o.B
        for c in('cik','avail','end','grade','sector_excl','rev','ni','name','sic'): o[c]=g[c].values if c in g else np.nan
        F.append(o.reset_index().rename(columns={'index':'cy'}))
    f=pd.concat(F,ignore_index=True); f=f[f.cik.notna()&f.grade.notna()]
    f['ontime']=(f.avail-f.end).dt.days<=200
    return f.replace([np.inf,-np.inf],np.nan)
def auc(x,y):
    x=pd.Series(np.asarray(x)).rank().values; y=np.asarray(y)>0; n=y.sum(); k=len(y)-n
    return (x[y].sum()-n*(n+1)/2)/(n*k) if n and k else np.nan
def boot(d,cols,B=1000,seed=0):
    rng=np.random.default_rng(seed); ix=[v for v in d.groupby('cik').indices.values()]; X=d[cols].values; y=d.Y.values; out=[]
    for _ in range(B):
        p=np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))]); out.append([auc(X[p,j],y[p]) for j in range(len(cols))])
    return np.array(out)
if __name__=='__main__':
    f=build(); f.to_parquet(H/'results'/'features.parquet')
    big=f[(f.grade!='X')&~f.sector_excl.fillna(False).astype(bool)&((f.rev>=1e9)|(f.ni>=1e8))&f.ontime&f.cy.between(2011,2020)].copy()
    for c,s in EXP.items(): big['p_'+c]=(s*big[c]).groupby(big.cy).rank(pct=True).fillna(.5)
    P=['p_'+c for c in EXP]
    big['per']=np.where(big.cy<=2016,'학습','확인')
    print(big.groupby('per').agg(n=('Y','size'),ciks=('cik','nunique'),miss=('Y',lambda s:s.isna().mean()),A=('A','mean'),B=('B','mean'),Y=('Y','mean')).round(3))
    print(big.groupby('cy').agg(n=('Y','size'),miss=('Y',lambda s:s.isna().mean()),A=('A','mean'),Y=('Y','mean')).round(3))
    print('결측률',big[list(EXP)].isna().mean().round(2).to_dict())
    tr=big[(big.per=='학습')&big.Y.notna()].reset_index(drop=True); te=big[(big.per=='확인')&big.Y.notna()].reset_index(drop=True)
    b1=boot(tr,P); b2=boot(te,P); R=[]
    for j,c in enumerate(EXP): R.append(dict(지표=c,학습=auc(tr[P[j]],tr.Y),lo=np.quantile(b1[:,j],.05),hi=np.quantile(b1[:,j],.95),확인=auc(te[P[j]],te.Y),lo2=np.quantile(b2[:,j],.05),hi2=np.quantile(b2[:,j],.95)))
    R=pd.DataFrame(R); R['선택']=R.lo>.5; R.to_csv(H/'results'/'auc.csv',index=False,encoding='utf-8-sig'); print(R.round(3).to_string())
    sel=list(R[R.선택].지표); print('선택',sel)
    for d in(tr,te,big): d['comp']=d[['p_'+c for c in sel]].mean(axis=1)
    for n,d in(('학습',tr),('확인',te)):
        b=boot(d,['comp','p_roic_med5']); df=b[:,0]-b[:,1]
        print(n,'합성 %.3f [%.3f,%.3f]'%(auc(d.comp,d.Y),*np.quantile(b[:,0],[.05,.95])),'roic %.3f'%auc(d.p_roic_med5,d.Y),'차 [%.3f,%.3f]'%tuple(np.quantile(df,[.05,.95])))
        q=d.groupby('cy').comp.rank(pct=True); q=np.ceil(q*5); print(d.groupby(q)[['Y','A','B']].mean().round(3).assign(n=d.groupby(q).size()))
    z=big.assign(Y=big.Y.fillna(0)).reset_index(drop=True)
    for n in('학습','확인'): d=z[z.per==n]; print('민감도 결측=실패',n,round(auc(d.comp,d.Y),3),'기저율',round(d.Y.mean(),3))
    for t in('A','B'): print('부분 결과',t,[round(auc(d.comp,d[t]),3) for d in(tr,te)],'roic',[round(auc(d.p_roic_med5,d[t]),3) for d in(tr,te)])
    (H/'results'/'selected.txt').write_text(','.join(sel),encoding='utf-8')
