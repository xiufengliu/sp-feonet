import os, csv, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), 'figures_out'))
# ---- read locality_budget.csv : family,lambda_bar,R,tau_trunc,lam_pow_R ----
bud = {}
for r in csv.DictReader(open('locality_budget.csv')):
    if r['R'] in ('Rstar',): continue
    bud.setdefault(r['family'], {})[int(r['R'])] = float(r['tau_trunc'])
# ---- read floor_confirm.csv : family,R,floor_tau,achieved_relL2 ----
fc = list(csv.DictReader(open('floor_confirm.csv')))

style = {  # label, color, marker
 'screened_c16': ('Screened c=16', '#1b7837', 'o'), 'screened_c4': ('Screened c=4', '#5aae61', 's'),
 'screened_c1': ('Screened c=1', '#a6dba0', '^'), 'poisson': ('Poisson', '#762a83', 'D'),
 'darcy': ('Darcy', '#9970ab', 'v'), 'aniso_a8': ('Anisotropic 8:1', '#c2a5cf', 'P'),
 'helmholtz': ('Helmholtz', '#40004b', 'X'), 'advdiff_pe5': ('Convection Pe=5', '#fdae61', '>'),
 'advdiff_pe20': ('Convection Pe=20', '#f46d43', '<'), 'advdiff_pe40': ('Convection Pe=40', '#d73027', 'h')}

fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.4, 3.9))
# Panel A: locality floor tau(R)
order = ['screened_c16','screened_c4','screened_c1','aniso_a8','poisson','darcy','helmholtz','advdiff_pe5','advdiff_pe20','advdiff_pe40']
for fam in order:
    if fam not in bud: continue
    Rs = sorted(bud[fam]); ys = [max(bud[fam][R], 1e-4) for R in Rs]
    lab, col, mk = style[fam]
    axa.semilogy(Rs, ys, marker=mk, color=col, label=lab, lw=1.6, ms=5)
axa.axhline(0.01, ls=':', color='0.4', lw=1.2)
axa.text(5.55, 0.0123, '1%', fontsize=8, color='0.3')
axa.set_xlabel('receptive field $R=Lr$ (graph hops)'); axa.set_ylabel(r'locality floor $\tau(R)$')
axa.set_title('(a) Achievable floor by operator family', fontsize=10)
axa.set_xticks(range(1,7)); axa.grid(alpha=0.25, which='both')
axa.legend(fontsize=6.3, ncol=2, loc='lower left', framealpha=0.9)
# Panel B: achieved vs floor
fams_b = sorted(set(r['family'] for r in fc))
for fam in fams_b:
    xs = [float(r['floor_tau']) for r in fc if r['family']==fam]
    ys = [float(r['achieved_relL2']) for r in fc if r['family']==fam]
    lab, col, mk = style[fam]
    axb.loglog(np.maximum(xs,3e-3), ys, marker=mk, color=col, ls='none', ms=7, label=lab)
lo, hi = 3e-3, 1.0
axb.plot([lo,hi],[lo,hi],'k--',lw=1,alpha=0.6)
axb.text(0.02, 0.013, 'floor = achieved', rotation=34, fontsize=7.5, color='0.35')
axb.fill_between([lo,hi],[lo,hi],[lo,lo], color='0.92', zorder=0)  # below floor = forbidden
axb.text(0.12, 5e-3, 'below floor:\nimpossible', fontsize=7, color='0.45', ha='center')
axb.set_xlabel(r'locality floor $\tau(R)$'); axb.set_ylabel('achieved relative $L_2$')
axb.set_title('(b) Trained error never breaks the floor', fontsize=10)
axb.set_xlim(lo,hi); axb.set_ylim(lo,hi); axb.grid(alpha=0.25, which='both')
axb.legend(fontsize=6.3, loc='upper left', framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT,'locality_floor.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT,'locality_floor.png'), dpi=160, bbox_inches='tight')
print('wrote figures/locality_floor.pdf (+png)')
