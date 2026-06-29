import csv, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = os.path.abspath(os.path.join('figures_out'))
rows={}
for fn in ('scale_v2.csv','scale_xl.csv'):
    for r in csv.DictReader(open(fn)):
        rows[int(r['N'])] = r            # dedupe by N, xl overrides
data=sorted(rows.values(), key=lambda r:int(r['N']))
N=np.array([int(r['N']) for r in data])
spp=np.array([int(r['sp_params']) for r in data])
dp=np.array([int(r['dense_params']) for r in data])
spms=np.array([float(r['sp_ms']) for r in data])
nnz=np.array([int(r['nnz']) for r in data])
fig,(a,b)=plt.subplots(1,2,figsize=(9.2,3.7))
a.loglog(N,dp,'s-',color='#c0392b',label='Dense surrogate',ms=5,lw=1.6)
a.loglog(N,spp,'o-',color='#2e6da4',label='SP-FEONet',ms=5,lw=1.6)
a.loglog(N,nnz,'^--',color='#5aae61',label='mask nonzeros',ms=4,lw=1.3)
a.set_xlabel('degrees of freedom $N$'); a.set_ylabel('count')
a.set_title('(a) Parameters / memory vs $N$',fontsize=10); a.grid(alpha=0.25,which='both'); a.legend(fontsize=8,loc='upper left')
a.annotate('fixed: 5,957',(N[-1],spp[-1]),(N[-1]*0.18,spp[-1]*2.4),fontsize=8,color='#2e6da4',
           arrowprops=dict(arrowstyle='->',color='#2e6da4',lw=1))
# linear reference slope on latency
b.loglog(N,spms,'o-',color='#2e6da4',ms=5,lw=1.6,label='SP-FEONet latency')
ref=spms[3]*(N/N[3]); b.loglog(N,ref,':',color='0.5',lw=1.3,label='$O(N)$ reference')
b.set_xlabel('degrees of freedom $N$'); b.set_ylabel('forward latency (ms)')
b.set_title('(b) Inference latency vs $N$',fontsize=10); b.grid(alpha=0.25,which='both'); b.legend(fontsize=8,loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(OUT,'scalability.pdf'),bbox_inches='tight')
fig.savefig(os.path.join(OUT,'scalability.png'),dpi=160,bbox_inches='tight')
print(f"wrote scalability.pdf  N range {N.min()}..{N.max()}  ({len(N)} points)")
print(f"SP params constant: {set(spp)};  Dense at Nmax: {dp[-1]:,};  ratio {dp[-1]/spp[-1]:.0f}x")
