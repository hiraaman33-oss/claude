import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
exec(open('xrd_load.py').read())
COL=['#1f2a44','#e07030','#9aa5b1','#2a9d8f','#8e44ad']
order=[0,2,3,4,1]   # bottom -> top
fig=plt.figure(figsize=(14,8.5)); gs=fig.add_gridspec(1,2,width_ratios=[3.3,1],wspace=0.14)
ax=fig.add_subplot(gs[0]); ia=fig.add_subplot(gs[1])
OFF=12.0
for j,k in enumerate(order):
    lab,f=FILES[k]; x,y=load(f); y=np.clip(savgol_filter(y,5,2),1,None); y=y/np.median(y[(x>45)&(x<55)])
    ax.plot(x,y*OFF**j,color=COL[k],lw=.9,label=lab)
    pass
refs=[(28.44,'Si(111)','#555'),(38.12,'Ag(111)','#c0392b'),(44.28,'Ag(200)','#c0392b'),(58.86,'Si(222)*','#555'),(61.69,'Si(400) Kβ','#999'),(64.43,'Ag(220)','#c0392b'),(69.13,'Si(400)','#555'),(25.6,'Si(111) Kβ','#999')]
ytop=ax.get_ylim()[1] if False else 1e3*OFF**4*30
for p,l,c in refs:
    ax.axvline(p,color=c,lw=.7,ls='--' if 'Ag' in l else ':',zorder=0,alpha=.8)
    ax.text(p,OFF**5*30,l,rotation=90,ha='center',va='bottom',fontsize=9,color=c)
ax.set_yscale('log'); ax.set_xlim(4,71); ax.set_ylim(0.15,OFF**5*400)
ax.set_xlabel('2θ (degrees, Cu Kα)',fontsize=12); ax.set_ylabel('Intensity (log scale; each curve normalised to its background, offset ×12)',fontsize=11)
ax.set_yticks([])
ax.set_title('XRD of SiNW and Ag-decorated SiNW substrates',fontsize=13,pad=8)
# inset Ag(111)
for k in [1,3,4]:
    lab,f=FILES[k]; x,y=load(f); m=(x>36.5)&(x<40); s=savgol_filter(y,7,2)[m]
    ia.plot(x[m],s-np.percentile(s,10),color=COL[k],lw=1.2)
ia.axvline(38.12,color='#c0392b',lw=.7,ls='--'); ia.set_title('Ag(111) zoom (linear, background removed)',fontsize=10); ia.tick_params(labelsize=9); ia.set_xlabel('2θ (degrees)',fontsize=11); ia.set_ylabel('Counts',fontsize=10)
ia.text(37.98,ia.get_ylim()[1]*0.9,'Ag(111)\nref. 38.12°',color='#c0392b',fontsize=9,ha='right')
for s_ in ['top','right']: ia.spines[s_].set_visible(False)
for s_ in ['top','right']: ax.spines[s_].set_visible(False)
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='upper left',frameon=False,fontsize=10,bbox_to_anchor=(0.0,0.93))
ax.text(4.3,0.2,'* Si(222) is forbidden; seen through multiple diffraction in a (111) crystal.  Kβ = residual Cu Kβ line.  Dashed red = Ag (fcc) reference positions.',fontsize=8.5,color='#555')
fig.savefig('/home/user/claude/XRD_substrate/XRD_substrates_combined.png',dpi=200,bbox_inches='tight')
