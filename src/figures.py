import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/agenttrace-mpl')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,json,pathlib,collections
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results';F=R/'figures';TEAL='#269D95';RED='#E67C73';BLUE='#7793AA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def main():
 df=pd.DataFrame([json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()]);df=df[df.task_id_verified];df['failure']=~df.success.astype(bool)
 fig,ax=plt.subplots(1,3,figsize=(12,3.1),layout='constrained');s=pd.read_csv(O/'benchmark_summary.csv');ax[0].barh(s.benchmark,s.n,color=BLUE);ax[0].set(xlabel='Number of runs',title='(a) Benchmark coverage')
 ax[1].barh(s.benchmark,s.success_rate,color=TEAL);ax[1].set(xlabel='Task success rate',xlim=(0,1),title='(b) Outcome distribution');
 for fail,c,label in [(False,TEAL,'Success'),(True,RED,'Failure')]:
  x=np.sort(df.loc[df.failure==fail,'n_spans']);ax[2].plot(x,np.arange(1,len(x)+1)/len(x),color=c,label=label)
 ax[2].set(xlabel='Observed LLM calls',ylabel='Cumulative fraction',xscale='log',title='(c) Execution length');ax[2].legend();save(fig,'01_dataset')
 # Equal-run-weighted behavior composition by domain.
 cats=sorted({a for s in df.coarse for a in s});mat=[]
 for b,g in df.groupby('benchmark'):
  mat.append([np.mean([s.count(c)/max(1,len(s)) for s in g.coarse]) for c in cats])
 fig,ax=plt.subplots(figsize=(9,3),layout='constrained');im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=1);ax.set_xticks(range(len(cats)),cats,rotation=45,ha='right');ax.set_yticks(range(6),sorted(df.benchmark.unique()));ax.set_title('Mean within-run action share (each run weighted equally)');fig.colorbar(im,ax=ax,shrink=.8);save(fig,'02_actions')
 cats=sorted({a for s in df.coarse for a in s});mats=[]
 for fail in [False,True]:
  m=np.zeros((len(cats),len(cats)))
  for s in df.loc[df.failure==fail,'coarse']:
   for a,b in zip(s,s[1:]):m[cats.index(a),cats.index(b)]+=1
  mats.append(m/np.maximum(1,m.sum(axis=1,keepdims=True)))
 fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
 for ax,m,title in zip(axs,[*mats,mats[1]-mats[0]],['Success','Failure','Failure minus success']):
  im=ax.imshow(m,cmap='RdBu_r' if 'minus' in title else 'Blues',vmin=-.5 if 'minus' in title else 0,vmax=.5 if 'minus' in title else 1);ax.set_xticks(range(len(cats)),cats,rotation=90);ax.set_yticks(range(len(cats)),cats);ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.6)
 save(fig,'03_transitions')
 d=pd.read_csv(O/'patterns_discovery.csv');v=pd.read_csv(O/'patterns_holdout.csv');chosen=[]
 for direction in [True,False]:
  seen=set()
  for idx,row in d[(d.odds_ratio>1)==direction].sort_values('q').iterrows():
   key=frozenset(row.pattern.split(' > '))
   if key in seen:continue
   chosen.append(idx);seen.add(key)
   if len(seen)>=6:break
 s=d.loc[chosen].merge(v,on=['family','pattern'],suffixes=('_train','_test'));fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 yy=np.arange(len(s));labels=[r.family[:3]+': '+r.pattern for _,r in s.iterrows()]
 for ax,part,title in zip(axs,['train','test'],['Task-group discovery split','Unseen-task validation split']):
  ax.barh(yy-.16,s['success_support_'+part],height=.3,color=TEAL,label='Success');ax.barh(yy+.16,s['fail_support_'+part],height=.3,color=RED,label='Failure');ax.set_yticks(yy,labels if part=='train' else []);ax.invert_yaxis();ax.set(xlabel='Trajectory-level support',title=title,xlim=(0,1))
 axs[1].legend();save(fig,'04_patterns')
 e=pd.read_csv(O/'early_metrics.csv');fig,axs=plt.subplots(1,3,figsize=(11,3),layout='constrained')
 for m,c in zip(['prior','stats','bag','grams','patterns','fusion'],['#999999',BLUE,TEAL,'#466B94',RED,'#A17AAB']):
  s=e[(e.feature==m)&(e.representation=='fine')&(~e.shuffle)]
  for ax,metric in zip(axs[:2],['auroc','auprc']):
   z=s.groupby('k')[metric].agg(['mean','min','max']);ax.plot(z.index,z['mean'],'o-',label=m,color=c);ax.fill_between(z.index,z['min'],z['max'],color=c,alpha=.12)
 for ax,title in zip(axs[:2],['AUROC','Failure AUPRC']):ax.set(xlabel='Observed LLM calls K',ylabel=title,ylim=(0,1));ax.grid(alpha=.15)
 z=e[e.feature=='prior'].groupby('k').coverage.mean();axs[2].plot(z.index,z,'o-',color=BLUE);axs[2].set(xlabel='Observed LLM calls K',ylabel='Eligible test-run fraction',ylim=(0,1));axs[1].legend(fontsize=7,ncol=2);save(fig,'05_early_detection')
 s=e[(e.seed==2026)&(e.feature=='grams')];fig,ax=plt.subplots(figsize=(5.6,3),layout='constrained')
 for (rep,sh),g in s.groupby(['representation','shuffle']):ax.plot(g.k,g.auroc,'o-',label=rep+(' shuffled' if sh else ' ordered'))
 ax.set(xlabel='Observed LLM calls K',ylabel='Failure AUROC',ylim=(.45,1));ax.legend();save(fig,'06_ablation')
 c=pd.read_csv(O/'cold_transfer.csv');fig,axs=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
 for ax,axis in zip(axs,['benchmark','model']):
  z=c[c.axis==axis].pivot(index='heldout',columns='feature',values='auroc');im=ax.imshow(z,vmin=.4,vmax=.9,cmap='Blues');ax.set_yticks(range(len(z)),z.index);ax.set_xticks(range(len(z.columns)),z.columns);ax.set_title('Unseen tasks + unseen '+axis+' (K=5)')
  for i in range(len(z)):
   for j in range(len(z.columns)):ax.text(j,i,f'{z.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
 save(fig,'07_cold_transfer')
 # Match a successful/failed pair on the SAME original task, model, harness when possible.
 pairs=[]
 for key,g in df.groupby(['task_group','model']):
  if g.success.nunique()==2:
   a=g[g.success].iloc[0];b=g[~g.success].iloc[0]
   if a.n_spans>=5 and b.n_spans>=5:pairs.append((abs(a.n_spans-b.n_spans),a,b))
 _,a,b=sorted(pairs,key=lambda t:t[0])[0];cases=[];fig,axs=plt.subplots(2,1,figsize=(11,3.2),layout='constrained');palette=[{'api_error':RED,'code':'#809BAF','retrieve':'#9AAEB4','access':'#BCC8D0','finish':'#9EAEA5','modify':'#B6A6A0','communicate':'#A5B7BD','text':'#D0D9DD','missing_output':'#D7D1CA'}.get(c,'#A9B1BD') for c in cats]
 for ax,row,label,color in zip(axs,[a,b],['Success','Failure'],[TEAL,RED]):
  for j,act in enumerate(row.coarse):ax.barh(0,1,left=j,color=palette[cats.index(act)],edgecolor='white',linewidth=.4)
  ax.set(xlim=(0,max(len(a.coarse),len(b.coarse))),yticks=[],xlabel='Behavior event index',title=f'{label}: {row.benchmark}, {row.model}, {row.harness}');cases.append(row.to_dict())
  ax.title.set_color(color)
 from matplotlib.patches import Patch
 axs[0].legend(handles=[Patch(color=palette[i],label=c) for i,c in enumerate(cats)],loc='lower center',bbox_to_anchor=(.5,1.35),ncol=6,fontsize=7)
 save(fig,'08_matched_cases');(O/'case_studies.json').write_text(json.dumps(cases,indent=2,default=str))
 # Confounding is a central finding: compare pooled and within-task associations.
 controls=pd.read_csv(O/'patterns_controls.csv').merge(d[['family','pattern','odds_ratio']],on=['family','pattern']).drop_duplicates('pattern').head(8)
 fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained');yy=np.arange(len(controls))
 ax.scatter(controls.pooled_full_or,yy-.1,color=RED,label='Pooled cohort OR',s=28);ax.scatter(controls.task_cmh_or,yy+.1,color=BLUE,label='Within-task CMH OR',s=28);ax.axvline(1,color='#999999',lw=1);ax.set(xscale='log',xlabel='Failure odds ratio (log scale)',title='Task adjustment changes apparent behavioral risk');ax.set_yticks(yy,controls.pattern);ax.invert_yaxis();ax.legend(fontsize=8);save(fig,'09_task_confounding')
 fig,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
 for mode,c in [('grams',BLUE),('meta',RED),('meta_grams',TEAL)]:
  z=e[(e.feature==mode)&(e.representation=='fine')&(~e.shuffle)].groupby('k').auroc.mean();axs[0].plot(z.index,z,'o-',color=c,label=mode)
 axs[0].set(xlabel='Observed LLM calls K',ylabel='Failure AUROC',ylim=(.45,.85),title='Identity baseline is competitive');axs[0].legend(fontsize=8)
 ci=pd.read_csv(O/'ablation_cluster_ci.csv');z=ci[ci.contrast=='ordered_vs_shuffled'];axs[1].errorbar(z.k,z.delta_auroc,yerr=[z.delta_auroc-z.ci_low,z.ci_high-z.delta_auroc],fmt='o',capsize=4,color=BLUE);axs[1].axhline(0,color='#999999',lw=1);axs[1].set(xlabel='Observed LLM calls K',ylabel='Ordered minus shuffled AUROC',title='Task-cluster bootstrap, 95% interval');save(fig,'10_identity_and_order')
if __name__=='__main__':main()
