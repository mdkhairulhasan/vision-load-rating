"""Reproduce the supplemental figures and decision-risk calculations for CES 6876.
Run from the project root after Test A processing, Test B iPhone recovery and
07/08 summary/Monte Carlo. Reads existing results only. No RAW files required.
Uses the final experiment's fixed 40 mm tag and adopted rating scenario.
"""
import argparse
import pandas as pd,numpy as np,json, pathlib, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--results', default='results/runs')
ap.add_argument('--recovery', default='results/recovery')
ap.add_argument('--summary', default='results/summary_final_A')
ap.add_argument('--out', default='results/additional_analysis')
args=ap.parse_args()
RUNS=Path(args.results); RECOVERY=Path(args.recovery); SUMMARY=Path(args.summary); W=Path(args.out)
P=W/'plots'; P.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#24333D','xtick.color':'#45545D','ytick.color':'#45545D','text.color':'#24333D','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D1D9DC','axes.grid':True,'grid.color':'#E0E6E7','grid.alpha':.8,'axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','legend.frameon':False})
C=['#A56A00','#087F82','#A56A00','#087F82']; names=['Canon 2 m','iPhone 2 m','Canon 4 m','iPhone 4 m']; short=['C · 2 m','P · 2 m','C · 4 m','P · 4 m']; paths=[RUNS/f'A-{d}-55/{c}' for d in [2,4] for c in ['DSLR','IPHONE']]; A=[]; D=[]; S=[]
for p in paths:
 a=json.load(open(p/'analysis.json'));s=pd.read_csv(p/'states.csv');d=pd.read_csv(p/'track.csv').merge(s[['cycle','state','ref_mm']],on=['cycle','state'],validate='many_to_one');mask=d.state.between(1,5)
 if len(d)!=63 or d.detected.sum()!=63 or len(s)!=21 or mask.sum()!=45 or d.cycle.nunique()!=3:
  raise ValueError(f'Unexpected final Test A dataset: {p}; this reproduction script expects 63 detected frames, 3 cycles, 7 states.')
 def zero(x):return x-x[d.state.eq(0)].groupby(d.cycle).mean().reindex(d.cycle).to_numpy()
 def rms(x):return float(np.sqrt(np.mean(x*x)))
 def err(x):return rms(x[mask]-d.ref_mm[mask])
 a['hom_rmse']=err(zero(d.hom_down_unit*40));a['lat_max']=float(d.loc[mask,'lat_mm'].abs().max())
 # baseline-orientation projection; use constant median scale within each run
 r=np.deg2rad(d[d.state.eq(0)].groupby('cycle').roll_deg.mean().reindex(d.cycle).to_numpy());sc=a['scale_mm_per_px'];m=(-np.sin(r)*d.mov_x+np.cos(r)*d.mov_y)*sc;f=(-np.sin(r)*d.fix_x+np.cos(r)*d.fix_y)*sc
 a['moving_only']=err(zero(m));a['relative']=err(zero(m-f));a['scale_span']=json.load(open(p/'track_meta.json'))['scale_span_between_states_pct'];a['coverage']=[]
 for K in [.5,1]:
  st=s[s.state.between(1,5)];e=st.err_mm/st.ref_mm;ss=K*2.221/(1+K*(2.221-1));a['coverage'].append(int((abs(ss*e/(1+e))<=.05).sum()))
 A.append(a);D.append(d);S.append(s)
def save(fig,name):fig.savefig(P/f'{name}.png',dpi=200,bbox_inches='tight',pad_inches=.14);plt.close(fig)
# 4 panels response with 1:1 line, lower residual band separately
fig,axs=plt.subplots(2,2,figsize=(9.1,6.15),sharex=True,sharey=True)
for i,(ax,s) in enumerate(zip(axs.flat,S)):
 z=s[s.state.between(1,5)];ax.plot([0,11],[0,11],'--',lw=1.2,c='#87949C',label='1:1');
 for cyc,marker in [(1,'o'),(2,'s'),(3,'^')]:
  q=z[z.cycle.eq(cyc)];ax.scatter(q.ref_mm,q.cam_mm,c=C[i],marker=marker,s=38,alpha=.84,label=f'Cycle {cyc}')
 ax.set_title(f'{names[i]}  ·  RMSE {A[i]["rmse_mm"]:.3f} mm',fontweight='bold',fontsize=11);ax.set_xlim(0,11);ax.set_ylim(0,11);ax.set_aspect('equal',adjustable='box');ax.set_xticks([0,2,4,6,8,10]);ax.set_yticks([0,2,4,6,8,10])
for ax in axs[-1]:ax.set_xlabel('Spacer-derived displacement (mm)')
for ax in axs[:,0]:ax.set_ylabel('Camera displacement (mm)')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.02),fontsize=10);fig.tight_layout(rect=[0,0.04,1,1]);save(fig,'response')
# error distribution by reference state, grouped cameras
fig,axs=plt.subplots(1,2,figsize=(9.8,3.5),sharey=True)
for j,ax in enumerate(axs):
 for i in [j*2,j*2+1]:
  z=S[i][S[i].state.between(1,5)];g=z.groupby('ref_mm').err_mm.agg(['mean','std']);ax.errorbar(g.index+(i%2-.5)*.09,g['mean'],yerr=g['std'],marker='o',capsize=3,lw=1.7,color=C[i],label=names[i].split()[0])
 ax.axhline(0,color='#64727A',lw=1);ax.set_title(f'{2+2*j} m standoff',fontweight='bold');ax.set_xlabel('Spacer-derived displacement (mm)');ax.set_xticks([2,4,6,8,10]);ax.set_ylim(-.5,.5)
axs[0].set_ylabel('Mean error ± SD across 3 cycles (mm)');axs[1].legend(loc='lower right');fig.tight_layout();save(fig,'residual')
# lateral cycle 1 at 4m
fig,ax=plt.subplots(figsize=(8.4,3.5))
for i in [2,3]:
 g=D[i][D[i].cycle.eq(1)].groupby('state').lat_mm.mean();ax.plot(g.index,g.values,'o-',color=C[i],lw=2.5,label=names[i])
ax.set_xticks(range(7),[f'S{i}' for i in range(7)]);ax.set_ylabel('Apparent lateral displacement (mm)');ax.set_xlabel('Displacement state');ax.axhline(0,c='#64727A',lw=1);ax.legend(loc='upper left');fig.tight_layout();save(fig,'lateral')
# test B
b=pd.read_csv(RECOVERY/'B-2-55/IPHONE/track.csv');fig,ax=plt.subplots(figsize=(8.0,3.6));ax.plot(b.state,b.nominal_mm,'--o',c='#87949C',lw=1.8,label='Nominal target (not reference)');ax.plot(b.state,b.disp_mm,'-o',c=C[1],lw=2.6,label='Recovered iPhone');ax.set_xticks(range(7),[f'S{i}' for i in range(7)]);ax.set_ylabel('Displacement (mm)');ax.set_xlabel('Acquisition state');ax.legend(loc='upper left');ax.annotate(f'{b.disp_mm.iloc[5]:.2f} mm',(5,b.disp_mm.iloc[5]),xytext=(4.0,8.1),arrowprops={'arrowstyle':'-','color':C[1]},color=C[1]);fig.tight_layout();save(fig,'testb')
# exact requirement chart
fig,ax=plt.subplots(figsize=(8.0,3.7));x=np.linspace(0,25,200)
for K,col,label in [(.5,'#087F82','Eustis sensitivity'),(1,'#A56A00','Worst sensitivity')]:
 s=K*2.221/(1+K*(2.221-1));lo=-.05/(s+.05)*x;hi=.05/(s-.05)*x;ax.plot(x,hi,c=col,lw=2,label=label);ax.plot(x,lo,c=col,lw=2);ax.fill_between(x,lo,hi,color=col,alpha=.07)
ax.axhline(0,c='#64727A',lw=1);ax.set_xlabel('Expected structural displacement (mm)');ax.set_ylabel('Allowable signed measurement error (mm)');ax.legend(loc='upper left');fig.tight_layout();save(fig,'tolerance')
# run original MC model directly at its fitted distance values; produce additional risk with same draws
inp=pd.read_csv(SUMMARY/'mc_inputs.csv');cur=pd.read_csv(SUMMARY/'mc_curves_all.csv');prob={};
for scen in ['representative','worst_sensitivity']:
 prob[scen]=[[float(cur[(cur.setup==setup)&(cur.standoff_m==d)&(cur.scenario==scen)&(cur.delta_mm==delta)].p_within.iloc[0]) for delta in [5,10,25]] for d in [2,4] for setup in ['DSLR55','IPHONE5X']]
# Same fitted error model and final default sample-bias policy. The RF=1
# analysis varies the underlying model rating independently of the original
# Eustis true rating, keeping A=0.355 and expected deflection=5 mm fixed.
# Nonpositive readings are invalid, and excluded from pass (counted in nonpass).
z,zb,zo,zr=np.random.default_rng(1).standard_normal((4,20000));rfgrid=np.linspace(.90,1.10,201);risk=[];fig,ax=plt.subplots(figsize=(8.5,4.0));
for i,(d,setup) in enumerate([(d,s) for d in [2,4] for s in ['DSLR55','IPHONE5X']]):
 r=inp[inp.setup.eq(setup)].iloc[0];b0=r.rel_bias+r.rel_bias_sd*zb;co=r.bias_offset_cov/r.rel_bias_sd;aa=r.offset_px+co*zb+np.sqrt(max(0,r.offset_px_sd**2-co**2))*zo;scale=r.measured_mm_per_px_per_m*d;e=b0+scale*(aa+r.sigma_px*z)/5
 passprob=lambda rf:np.mean((e>-1)&(e<=(rf-1)/(1-.355)))
 y=[passprob(rf) for rf in rfgrid];ax.plot(rfgrid,y,lw=2.2,color=C[i],ls='-' if d==2 else '--',label=names[i]);risk.append([float(passprob(.98)),float(1-passprob(1.02))])
ax.axvline(1,c='#64727A',ls=':',lw=1.5);ax.axvspan(.9,1,color='#B04C3C',alpha=.06);ax.set_xlabel('Underlying model rating factor');ax.set_ylabel('Probability estimated RF ≥ 1');ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);ax.set_ylim(-.02,1.02);ax.legend(loc='lower right',ncol=2,fontsize=9);fig.tight_layout();save(fig,'risk')
# save computed values
out={'analysis':A,'prob':prob,'risk':risk,'testb':b[['state','nominal_mm','disp_mm']].to_dict('records'),'paired':[]}
for j in [0,2]:
 a=S[j].merge(S[j+1],on=['cycle','state']);v=a[a.state.between(1,5)].cam_mm_x-a[a.state.between(1,5)].cam_mm_y;out['paired'].append([float(v.mean()),float(np.sqrt(np.mean(v*v)))])
(W/'findings.json').write_text(json.dumps(out,indent=2))
# Flat tables for reporting and audit.
rows=[]
for i,a in enumerate(A):
 row={k:v for k,v in a.items() if not isinstance(v,(dict,list))}
 row['configuration']=names[i]; row['coverage_eustis_count']=a['coverage'][0]; row['coverage_worst_count']=a['coverage'][1]
 row['coverage_denominator']=15
 rows.append(row)
pd.DataFrame(rows).to_csv(W/'supplemental_metrics.csv',index=False)
pd.DataFrame([{'configuration':n,'false_acceptance_RF_0_98':r[0],'nonpass_RF_1_02_including_invalid':r[1]} for n,r in zip(names,risk)]).to_csv(W/'decision_risk.csv',index=False)
pd.DataFrame([{'scenario':scenario,'configuration':n,'delta_mm':delta,'p_within':v} for scenario,values in prob.items() for n,row in zip(names,values) for delta,v in zip([5,10,25],row)]).to_csv(W/'rating_coverage_tested_distances.csv',index=False)
print('MC',prob,'risk',risk);print('compensation',[(a['moving_only'],a['relative']) for a in A])
