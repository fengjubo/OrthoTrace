import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/agenttrace-mpl')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np,pandas as pd,pathlib,json
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final';F=R/'figures_final';TEAL='#269D95';RED='#E67C73';BLUE='#7793AA';GRAY='#B7C2CA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,n):
 fig.savefig(F/(n+'.pdf'),bbox_inches='tight');fig.savefig(F/(n+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def main():
 d=pd.read_csv(O/'trajectory_metadata.csv');fig,axs=plt.subplots(1,3,figsize=(11,3),layout='constrained');g=d[d.benchmark=='swebench'];axs[0].bar(['Raw success','Score = 1'],[g.raw_success.mean(),g.success.mean()],color=[GRAY,TEAL]);axs[0].set(ylim=(0,1),ylabel='SWE-bench success fraction',title='(a) Outcome semantics matter');a=d.groupby('model').size();axs[1].barh([{'gpt-5.2-2025-12-11':'GPT-5.2','gemini-3-pro-preview':'Gemini 3 Pro','claude-opus-4-5':'Claude Opus 4.5'}.get(x,x) for x in a.index],a,color=BLUE);axs[1].set(xlabel='Sessions (root-model identity)',title='(b) 482 model labels corrected');g=d.groupby('benchmark').success.agg(['mean','size']);axs[2].barh([{'tau2_telecom':'Tau2 Telecom','tau2_retail':'Tau2 Retail','tau2_airline':'Tau2 Airline','swebench':'SWE-bench','browsecompplus':'BrowseComp+','appworld':'AppWorld'}[x] for x in g.index],g['mean'],color=TEAL);axs[2].set(xlim=(0,1),xlabel='Full-task success fraction',title='(c) Unified benchmark outcomes');axs[2].set_xticks([0,.5,1]);axs[1].set_xticks([0,1000,2000]);save(fig,'01_unified_data_audit')
 e=pd.read_csv(O/'early_metrics.csv');fig,axs=plt.subplots(1,3,figsize=(11,3),layout='constrained')
 for method,col in [('prior',GRAY),('grams',BLUE),('meta',RED),('meta_grams',TEAL)]:
  z=e[(e.feature==method)&(e.representation=='fine')&(~e.shuffle)].groupby('k').auroc.agg(['mean','min','max']);axs[0].plot(z.index,z['mean'],'o-',color=col,label=method);axs[0].fill_between(z.index,z['min'],z['max'],color=col,alpha=.12)
 axs[0].set(xlabel='Observed chat calls K',ylabel='Failure AUROC',ylim=(.45,.85),title='(a) Corrected early-risk baselines');axs[0].legend(fontsize=7);z=e[e.feature=='prior'].groupby('k').coverage.mean();axs[1].plot(z.index,z,'o-',color=BLUE);axs[1].set(xlabel='Observed chat calls K',ylabel='Eligible test fraction',ylim=(0,1),title='(b) Survivor-cohort coverage')
 c=pd.read_csv(O/'cold_transfer.csv');z=c[(c.axis=='model')&(c.feature=='grams')];axs[2].barh(z.heldout,z.auroc,color=BLUE);axs[2].axvline(.5,color=GRAY);axs[2].set(xlim=(0,1),xlabel='AUROC: cold task + cold model',title='(c) Transfer remains limited');save(fig,'02_corrected_early_and_transfer')
 m=pd.read_csv(O/'mining_metrics.csv');styles={'global_or':RED,'task_only':GRAY,'dual_adjusted':BLUE,'cab':TEAL};fig,axs=plt.subplots(1,3,figsize=(11,3),layout='constrained')
 for method,col in styles.items():
  g=m[(m.representation=='ordered')&(m.method==method)]
  for ax,metric in zip(axs,['replication','task_model','task_harness']):
   z=g.groupby('k')[metric].agg(['mean','min','max']);ax.plot(z.index,z['mean'],'o-',color=col,label=method,ms=4);ax.fill_between(z.index,z['min'],z['max'],color=col,alpha=.12)
 for ax,title in zip(axs,['Held-out direction replication','Same task + model concordance','Same task + harness concordance']):ax.set(xlabel='Requested library size K',ylabel=title,ylim=(-.02,1.04) if ax==axs[0] else (.4,.7));ax.set_xticks([5,10,20])
 axs[0].legend(fontsize=7);axs[1].axhline(.5,color=GRAY,lw=.7);axs[2].axhline(.5,color=GRAY,lw=.7);save(fig,'03_common_direction_ranking')
 b=pd.read_csv(O/'mining_paired_bootstrap.csv');q=pd.read_csv(O/'ordered_vs_refit_unordered.csv');fig,axs=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
 for ax,z,title in [(axs[0],b[(b.k==10)&(b.method=='cab')&(b.baseline=='dual_adjusted')&(b.context.isin(['task_model','task_harness']))],'Full CAB minus simple dual adjustment'),(axs[1],q[(q.k==10)&(q.method=='cab')&(q.context.isin(['task_model','task_harness']))],'Ordered minus refitted unordered CAB')]:
  z=z.reset_index(drop=True);ax.errorbar(z.delta,np.arange(len(z)),xerr=[z.delta-z.ci_low,z.ci_high-z.delta],fmt='o',capsize=3,color=BLUE);ax.axvline(0,color=GRAY,lw=.8);ax.set_yticks(range(len(z)),[str(r.seed)+' / '+r.context.replace('task_','') for _,r in z.iterrows()]);ax.invert_yaxis();ax.set(xlabel='Paired task concordance difference (95% bootstrap)',title=title)
 save(fig,'04_incremental_value_and_count_control')
 s=pd.read_csv(O/'semisynthetic.csv');fig,axs=plt.subplots(1,3,figsize=(11,3.1),layout='constrained');styles2={**styles,'oracle_context_reference':'#475569'}
 for ax,regime,title in zip(axs[:2],['task','joint'],['Task confounding','Unresolved joint confounding']):
  for method,col in styles2.items():
   z=s[(s.regime==regime)&(s.method==method)].groupby('strength').precision_at4.agg(['mean','min','max']);ax.plot(z.index,z['mean'],'o--' if method=='oracle_context_reference' else 'o-',color=col,label=method,ms=4);ax.fill_between(z.index,z['min'],z['max'],color=col,alpha=.08)
  ax.set(xlabel='Confounding strength',ylabel='Known direct-pattern Precision@4',ylim=(-.03,1.04),title=title)
 axs[0].legend(fontsize=6.7);g=s[(s.regime=='joint')&(s.strength==3)&(s.method=='cab')];axs[2].bar(['True cues\nselected','Context-only\ncues selected','Held-out\ndirection'],[g.precision_at4.mean(),g.false_context_at4.mean(),g.heldout_direction.mean()],color=[TEAL,RED,BLUE]);axs[2].set(ylim=(0,1.04),ylabel='Fraction of requested top 4',title='Replication can preserve false cues');fig.suptitle('Controlled semi-synthetic ranking test: real contexts, synthetic outcomes',fontsize=11);save(fig,'05_semisynthetic_identification_boundary')
 library=json.loads((O/'pattern_knowledge.json').read_text());pats=[p for p in library if p['status']=='internally replicated'][:8];domains=sorted(d.benchmark.unique());matrix=np.full((len(pats),len(domains)),np.nan)
 for i,p in enumerate(pats):
  for cx in p['contexts']:
   if cx['axis']=='benchmark':matrix[i,domains.index(cx['group'])]=cx['delta']
 cmap=LinearSegmentedColormap.from_list('risk',[TEAL,'#FFFFFF',RED]);cmap.set_bad('#E4E9ED');fig,ax=plt.subplots(figsize=(10,3.8),layout='constrained');im=ax.imshow(matrix,cmap=cmap,vmin=-.2,vmax=.2,aspect='auto');ax.set_xticks(range(len(domains)),domains,rotation=25,ha='right');ax.set_yticks(range(len(pats)),[p['family'][:3]+': '+p['pattern'] for p in pats]);ax.set_title('Real-pattern scope: task-adjusted association within benchmark');fig.colorbar(im,ax=ax,label='Failure minus success prevalence');ax.set_xlabel('Gray cells: fewer than five informative tasks; subgroup adjustment is task-only',fontsize=8);save(fig,'06_pattern_scope_atlas')
 c=json.loads((R/'results_phase2/evidence_cases.json').read_text())[0];fig,axs=plt.subplots(3,1,figsize=(11,4.5),layout='constrained',gridspec_kw={'height_ratios':[1,1,1.1]})
 for ax,which,col in [(axs[0],'success',TEAL),(axs[1],'failure',RED)]:
  for v in c[which+'_timeline']:ax.scatter(v['tool_index'],0,color={'error':RED,'ok':TEAL}.get(v['feedback'],BLUE),marker='x' if v['feedback']=='error' else 'o',s=22)
  ax.set(yticks=[],xlabel='Original tool-span index (linked records)',title=f"Final {which}: {c[which]['model']} / {c[which]['harness']}");ax.title.set_color(col)
 from matplotlib.lines import Line2D
 axs[0].legend(handles=[Line2D([],[],marker='x',ls='',color=RED,label='Explicit execution error'),Line2D([],[],marker='o',ls='',color=TEAL,label='Exit code 0'),Line2D([],[],marker='o',ls='',color=BLUE,label='Other feedback')],loc='upper right',fontsize=7,ncol=3)
 axs[2].axis('off');axs[2].text(0,1,'Task django__django-15315; same harness; models differ.\nSetup error: ModuleNotFoundError: No module named \'repro_app\' [exit 1]\nRevised reproduction: "Assertion failed: f is not in d"        [exit 0]\nExecution status is not task correctness or a validated root cause.',family='DejaVu Sans Mono',fontsize=9,va='top');save(fig,'07_source_evidence_semantic_boundary')
if __name__=='__main__':main()
