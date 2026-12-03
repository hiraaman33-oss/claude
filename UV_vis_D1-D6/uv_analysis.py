exec(open('uv_load.py').read())
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
OUT='/home/user/claude/UV_vis_D1-D6/'; os.makedirs(OUT,exist_ok=True)
x=data['D1'][0][1]
M={s:np.mean([y for _,_,y in L],0) for s,L in data.items()}; SD={s:np.std([y for _,_,y in L],0,ddof=1) for s,L in data.items()}
B=M['D6']
lab={'D1':'D1 · 1000 µg/mL','D2':'D2 · 100 µg/mL','D3':'D3 · 10 µg/mL','D4':'D4 · 1 µg/mL','D5':'D5 · 0.5 µg/mL','D6':'D6 · file: 1 ng/mL'}
col={'D1':'#e07030','D2':'#2a9d8f','D3':'#8e44ad','D4':'#c0392b','D5':'#5b6b7a','D6':'#9aa5b1'}
conc={'D1':1000,'D2':100,'D3':10,'D4':1,'D5':0.5,'D6':0.001}
SAT=3.0
def A(y,w): return y[np.argmin(abs(x-w))]
fig=plt.figure(figsize=(15,9.5)); gs=fig.add_gridspec(2,3,height_ratios=[1,1],hspace=0.32,wspace=0.28)
a=fig.add_subplot(gs[0,:2])
for s in M:
    y=M[s].copy(); bad=(y>SAT)
    yy=np.where(bad,np.nan,y); a.plot(x,yy,color=col[s],lw=1.6,label=lab[s])
    if bad.any(): a.plot(x[bad],np.clip(y[bad],0,4.2),color=col[s],lw=.6,ls=':',alpha=.6)
a.axhspan(SAT,4.3,color='#ddd',alpha=.5,lw=0); a.text(203,SAT+0.12,'A > 3: detector saturated – not usable',fontsize=9,color='#555')
a.axvline(260,color='k',lw=.6,ls='--'); a.text(261,2.6,'PS phenyl band\n(~260 nm)',fontsize=9)
a.set_xlim(200,400); a.set_ylim(0,4.3); a.set_xlabel('Wavelength (nm)'); a.set_ylabel('Absorbance'); a.legend(frameon=False,fontsize=9.5); a.set_title('(a) UV-vis spectra (mean of 3 scans each)',loc='left',fontsize=11)
b=fig.add_subplot(gs[0,2])
for s in ['D1','D2','D3']:
    m=(x>=240)&(x<=290); y=M[s]-B; y=y[m]/y[m][np.argmin(abs(x[m]-260))]
    b.plot(x[m],y,color=col[s],lw=1.6,label=lab[s])
for w in (249,255,260,269): b.axvline(w,color='#999',lw=.6,ls=':')
b.text(249,1.105,'249',ha='center',fontsize=8,color='#666'); b.text(255,1.105,'255',ha='center',fontsize=8,color='#666'); b.text(260,1.105,'260',ha='center',fontsize=8,color='#666'); b.text(269,1.105,'269',ha='center',fontsize=8,color='#666')
b.set_xlim(240,290); b.set_ylim(0.5,1.14); b.set_xlabel('Wavelength (nm)'); b.set_ylabel('Absorbance (normalised at 260 nm)'); b.legend(frameon=False,fontsize=9,loc='upper right'); b.set_title('(b) PS fine structure, 240–290 nm',loc='left',fontsize=11)
# calibration
rows=[]
Y6=np.array([y for _,_,y in data['D6']])
for s in M:
    Ys=np.array([y for _,_,y in data[s]])
    r=dict(sample=s,label=lab[s],nominal_ug_per_mL=conc[s] if s!='D6' else '1 ng/mL (file name)')
    for w in (220,260,300,400):
        i=np.argmin(abs(x-w)); r[f'A{w}_mean']=Ys[:,i].mean(); r[f'A{w}_SD']=Ys[:,i].std(ddof=1); r[f'net_A{w}']=Ys[:,i].mean()-B[i]
    rows.append(r)
T=pd.DataFrame(rows)
lod={w:3*Y6[:,np.argmin(abs(x-w))].std(ddof=1)*np.sqrt(2) for w in (220,260)}
c_=fig.add_subplot(gs[1,0:2])
for w,mk in [(260,'o'),(220,'s')]:
    xs=[];ys=[]
    for s in ['D1','D2','D3','D4']:
        v=T.set_index('sample').loc[s,f'net_A{w}']; raw=T.set_index('sample').loc[s,f'A{w}_mean']
        if raw>SAT: continue
        xs.append(conc[s]); ys.append(v)
        c_.scatter(conc[s],v,marker=mk,s=70,color=col[s],edgecolor='k',zorder=3)
    c_.scatter(0.5,lod[w]*0.55,marker=mk,s=70,facecolor='white',edgecolor=col['D5'],lw=1.5,zorder=3)
    c_.plot(xs,ys,color='#444' if w==260 else '#999',lw=1,ls='-' if w==260 else '--',label=f'net A at {w} nm')
    c_.axhline(lod[w],color='#444' if w==260 else '#999',lw=.8,ls=':')
c_.text(1500,lod[260]*1.15,'3σ noise floor',fontsize=8.5,color='#444',ha='right')
c_.set_xscale('log'); c_.set_yscale('log'); c_.set_xlim(0.3,2000); c_.set_ylim(8e-4,8)
c_.set_xlabel('Nominal PS concentration (µg/mL)'); c_.set_ylabel('Absorbance minus D6'); c_.legend(frameon=False,fontsize=9,loc='upper left')
c_.text(0.56,1.1e-3,'D5: same as blank\n(not detected)',fontsize=8.5,color='#5b6b7a')
c_.set_title('(c) Concentration response (filled = detected, open = not detected)',loc='left',fontsize=11)
d=fig.add_subplot(gs[1,2])
for s in M:
    m=(x>=290)&(x<=400); d.plot(x[m],M[s][m],color=col[s],lw=1.5,label=s)
d.set_xlim(290,400); d.set_yscale('log'); d.set_xlabel('Wavelength (nm)'); d.set_ylabel('Absorbance (log)'); d.legend(frameon=False,fontsize=8.5,ncol=2)
d.set_title('(d) Light scattering tail (no absorption here)',loc='left',fontsize=11)
fig.savefig(OUT+'UV_vis_D1-D6_analysis.png',dpi=180,bbox_inches='tight')
T.to_pickle('uv_T.pkl'); print(T.round(4).to_string()); print('LOD',lod)
