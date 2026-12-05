import numpy as np, pandas as pd, glob, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
U='/root/.claude/uploads/a2c2f359-63aa-5c06-a173-74003b657340/'
OUT='/home/user/claude/XRD_substrate/'
def grp(n):
    n=n.lower()
    if 'agsinw' in n or 'ag_sinw' in n or 'ag_si_nw' in n: return 'AgSiNW'
    if 'ag_si' in n or 'agsi' in n: return 'AgSi'
    if 'sinw' in n: return 'SiNW'
G={'SiNW':[],'AgSi':[],'AgSiNW':[]}
for f in sorted(glob.glob(U+'*.ASC')+glob.glob(U+'*.asc')):
    G[grp(os.path.basename(f))].append(f)
LAB={'SiNW':'SiNW – silicon nanowires','AgSi':'AgSi – Ag-coated Si wafer','AgSiNW':'AgSiNW – Ag-coated Si nanowires'}
COL={'SiNW':'#1f2a44','AgSi':'#e07030','AgSiNW':'#2a9d8f'}
def g0(t,a,c,w,b0,b1): return a*np.exp(-4*np.log(2)*(t-c)**2/w**2)+b0+b1*(t-c)
def snr(f,pos):
    d=np.loadtxt(f); X,Y=d[:,0],d[:,1]; m=abs(X-pos)<1.3
    try: p,_=curve_fit(g0,X[m],Y[m],p0=[max(Y[m].max()-np.median(Y[m]),1),pos,0.3,np.median(Y[m]),0],bounds=([0,pos-0.5,0.04,-np.inf,-np.inf],[np.inf,pos+0.5,1.5,np.inf,np.inf]),maxfev=20000)
    except Exception: return 0
    return p[0]/np.std(Y[m]-g0(X[m],*p))
SEL={};SCORE=[]
for k,fs in G.items():
    sc=[(snr(f,38.12),f) for f in fs]; SCORE+=[dict(substrate=k,file=os.path.basename(f).split('-',1)[1],Ag111_SNR=round(v,1)) for v,f in sc]
    SEL[k]=max(sc)[1]
DATA={k:np.loadtxt(f) for k,f in SEL.items()}; N={k:1 for k in G}
RAW={os.path.basename(f).split('-',1)[1]:np.loadtxt(f) for fs in G.values() for f in fs}
# peak fits on averaged patterns
def g(t,a,c,w,b0,b1): return a*np.exp(-4*np.log(2)*(t-c)**2/w**2)+b0+b1*(t-c)
lam=1.5406
refs=[('Si(111) Kβ',25.6),('Si(111)',28.44),('Ag(111)',38.12),('Ag(200)',44.28),('Si(220)',47.30),('Si(311)',56.12),('Si(222)',58.86),('Si(400) Kβ',61.69),('Ag(220)',64.43),('Si(400)',69.13)]
rows=[]
for k in G:
    x,y=DATA[k][:,0],DATA[k][:,1]
    for name,pos in refs:
        m=abs(x-pos)<1.3; X,Y=x[m],y[m]
        try: p,_=curve_fit(g,X,Y,p0=[max(Y.max()-np.median(Y),1),pos,0.3,np.median(Y),0],bounds=([0,pos-0.5,0.04,-np.inf,-np.inf],[np.inf,pos+0.5,1.5,np.inf,np.inf]),maxfev=20000)
        except Exception: continue
        res=np.std(Y-g(X,*p)); det=p[0]>5*res
        rows.append(dict(substrate=k,file=os.path.basename(SEL[k]).split('-',1)[1],reflection=name,ref_2theta=pos,fitted_2theta=round(p[1],3) if det else None,
          height_counts=round(p[0],1) if det else None,FWHM_deg=round(p[2],3) if det else None,
          d_spacing_A=round(lam/(2*np.sin(np.radians(p[1]/2))),4) if det else None,
          Scherrer_nm=round(0.9*lam/(np.radians(p[2])*np.cos(np.radians(p[1]/2)))/10) if det and name.startswith('Ag') else None,detected='yes' if det else 'no'))
T=pd.DataFrame(rows)
# figure
fig=plt.figure(figsize=(14,7.5)); gs=fig.add_gridspec(1,2,width_ratios=[3.3,1],wspace=0.15)
ax=fig.add_subplot(gs[0]); ia=fig.add_subplot(gs[1]); OFF=15
for j,k in enumerate(['SiNW','AgSiNW','AgSi']):
    x,y0=DATA[k][:,0],DATA[k][:,1]; y=np.clip(savgol_filter(y0,5,2),0.5,None); y=y/np.median(y[(x>45)&(x<55)])
    ax.plot(x,y*OFF**j,color=COL[k],lw=1,label=f'{LAB[k]}  [{os.path.basename(SEL[k]).split("-",1)[1].replace(".ASC","")}]')
    m=(x>36.5)&(x<40); s=savgol_filter(y0,7,2)[m]; ia.plot(x[m],s-np.percentile(s,10),color=COL[k],lw=1.4)
for p,l,c in [(28.44,'Si(111)','#555'),(38.12,'Ag(111)','#c0392b'),(44.28,'Ag(200)','#c0392b'),(58.86,'Si(222)*','#555'),(61.69,'Si(400) Kβ','#999'),(64.43,'Ag(220)','#c0392b'),(69.13,'Si(400)','#555'),(25.6,'Si(111) Kβ','#999')]:
    if p<20: continue
    ax.axvline(p,color=c,lw=.7,ls='--' if 'Ag' in l else ':',zorder=0)
    ax.text(p,OFF**3*400,l,rotation=90,ha='center',va='bottom',fontsize=9,color=c)
ax.set_yscale('log'); ax.set_xlim(20,70.5); ax.set_ylim(0.2,OFF**3*9000); ax.set_yticks([])
ax.set_xlabel('2θ (degrees, Cu Kα)',fontsize=12); ax.set_ylabel('Intensity (log; normalised to background, offset)',fontsize=11)
h,l=ax.get_legend_handles_labels(); fig.legend(h[::-1],l[::-1],loc='lower center',ncol=3,frameon=False,fontsize=11,bbox_to_anchor=(0.5,-0.06))
ax.text(20.3,0.25,'* Si(222) is forbidden; it appears by multiple diffraction in a (111) wafer.  Kβ = residual Cu Kβ line.',fontsize=8.5,color='#555')
for s_ in ['top','right']: ax.spines[s_].set_visible(False); ia.spines[s_].set_visible(False)
ia.axvline(38.12,color='#c0392b',lw=.7,ls='--'); ia.set_title('Ag(111) zoom (linear, background removed)',fontsize=10)
ia.set_xlabel('2θ (degrees)',fontsize=11); ia.set_ylabel('Counts',fontsize=10)
ax.set_title('XRD of the three substrates',fontsize=13)
fig.savefig(OUT+'XRD_3_substrates.png',dpi=200,bbox_inches='tight')
# excel
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.drawing.image import Image
XL=OUT+'XRD_3_substrates.xlsx'
x=None
files=pd.DataFrame([dict(substrate=k,description=LAB[k],file=os.path.basename(f).split('-',1)[1],range_2theta=f"{np.loadtxt(f)[0,0]:.1f}–{np.loadtxt(f)[-1,0]:.1f}",step=round(np.diff(np.loadtxt(f)[:2,0])[0],4),max_counts=round(np.loadtxt(f)[:,1].max())) for k,fs in G.items() for f in fs])
sel=pd.DataFrame([dict(substrate=k,selected_file=os.path.basename(f).split('-',1)[1]) for k,f in SEL.items()]); score=pd.DataFrame(SCORE)
with pd.ExcelWriter(XL,engine='openpyxl') as w:
    files.to_excel(w,sheet_name='Files',index=False); T.to_excel(w,sheet_name='Peaks',index=False); sel.to_excel(w,sheet_name='Selected_scans',index=False); score.to_excel(w,sheet_name='Scan_quality',index=False)
    for k in G: pd.DataFrame({'2theta (deg)':DATA[k][:,0],'counts':DATA[k][:,1]}).to_excel(w,sheet_name=f'Plotted_{k}',index=False)
    for n,a in RAW.items(): pd.DataFrame({'2theta':a[:,0],'counts':a[:,1]}).to_excel(w,sheet_name=n.replace('.ASC','')[:31],index=False)
wb=load_workbook(XL)
for ws in wb:
    for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='305496')
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=18
ws=wb.create_sheet('Figure'); im=Image(OUT+'XRD_3_substrates.png'); im.width,im.height=im.width*.4,im.height*.4; ws.add_image(im,'A1'); wb.save(XL)
print(pd.DataFrame(SCORE).to_string(index=False)); print({k:os.path.basename(f) for k,f in SEL.items()}); print(T[T.detected=='yes'].to_string(index=False))
