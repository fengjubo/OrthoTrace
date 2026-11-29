import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/agenttrace-mpl')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phase2_common import *
F=R/'figures_phase2';TEAL='#269D95';RED='#E67C73';BLUE='#7793AA';GRAY='#B3BEC5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def main():
 audit=json.loads((O/'pattern_audit_counts.json').read_text());a=pd.read_csv(O/'legacy_318_context_audit.csv');fig,axs=plt.subplots(1,3,figsize=(11,3),layout='constrained');axs[0].bar(['Chat-only\nmodel identity','Root-model\nidentity'],[147,0],color=[RED,BLUE]);axs[0].set(ylabel='Mixed-outcome strict groups',title='(a) Identity audit invalidates repeats')
 z=a.audit_status.value_counts().reindex(['stable_point','weakened','reversed','unidentified'],fill_value=0);axs[1].barh(['Stable point estimate','Weakened','Reversed','Unidentified'],z,color=[TEAL,BLUE,RED,GRAY]);axs[1].set(xlabel='Number of frozen patterns',title='(b) Context sensitivity: 318 patterns')
 for status,col in [('stable_point',TEAL),('weakened',BLUE),('reversed',RED)]:
  g=a[a.audit_status==status];axs[2].scatter(g.pooled_delta,g.tm_delta,s=12,color=col,alpha=.6,label=status)
 axs[2].axhline(0,color=GRAY,lw=.7);axs[2].axvline(0,color=GRAY,lw=.7);axs[2].set(xlabel='Pooled failure-minus-success support',ylabel='Task + model adjusted difference',title='(c) Pooled association can reverse');save(fig,'01_feasibility_and_confounding')
 e=pd.read_csv(O/'ranking_evaluation.csv');ctrl=pd.read_csv(O/'common_direction_evaluation.csv');allmetrics=pd.concat([e,ctrl]);styles={'support':GRAY,'global_or':RED,'global_or_ctxdir':'#C3A18D','adjusted':BLUE,'cab':TEAL}
 fig,axs=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
 for method,col in styles.items():
  g=allmetrics[(allmetrics.tag=='no_terminal')&(allmetrics.method==method)]
  for ax,metric in zip(axs,['direction_replication','task_model_concordance','task_harness_concordance']):
   z=g.groupby('k')[metric].agg(['mean','min','max']);ax.plot(z.index,z['mean'],'o-',color=col,label=method,ms=4);ax.fill_between(z.index,z['min'],z['max'],color=col,alpha=.1)
 for ax,title in zip(axs,['Held-out direction replication','Same task + model concordance','Same task + harness concordance']):ax.set(xlabel='Requested library size K',ylabel=title,ylim=(-.02,1.04) if ax==axs[0] else (.4,.7));ax.set_xticks([5,10,20])
 axs[1].axhline(.5,color=GRAY,lw=.8);axs[2].axhline(.5,color=GRAY,lw=.8);axs[0].legend(fontsize=7,ncol=2);save(fig,'02_ranking_replication_no_terminal')
 # Selected on training only; held-out effects and cluster SE show uncertainty explicitly.
 tr=pd.read_csv(O/'no_terminal_agent_actions_3101_train_patterns.csv');te=pd.read_csv(O/'no_terminal_agent_actions_3101_test_patterns.csv');sel=pd.read_csv(O/'no_terminal_agent_actions_3101_selection.csv');ix=sel[(sel.method=='cab')&(sel.k==10)].candidate.astype(int).to_numpy();fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained');yy=np.arange(len(ix));labels=[tr.iloc[i].family[:3]+': '+tr.iloc[i].pattern for i in ix]
 for ax,prefix,title in zip(axs,['tm','th'],['Task + model strata','Task + harness strata']):
  ax.scatter(tr.iloc[ix][prefix+'_delta'],yy-.12,color=GRAY,label='Train',s=18);ax.errorbar(te.iloc[ix][prefix+'_delta'],yy+.12,xerr=1.96*te.iloc[ix][prefix+'_se'],fmt='o',color=TEAL,ms=4,capsize=2,label='Held-out tasks, 95% normal interval');ax.axvline(0,color=GRAY,lw=.8);ax.set_yticks(yy,labels if prefix=='tm' else []);ax.invert_yaxis();ax.set(xlabel='Failure-minus-success pattern prevalence',title=title)
 fig.legend(*axs[1].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,-.02),ncol=2,fontsize=7);save(fig,'03_fixed_library_heldout_effects')
 fig,axs=plt.subplots(1,2,figsize=(9,3),layout='constrained')
 for ax,ctx,title in zip(axs,['task_model','task_harness'],['Same task + model','Same task + harness']):
  for j,m in enumerate(['global_or','support','adjusted','cab']):
   vals=[]
   for tag,suffix in [('primary',''),('no_terminal',''),('no_terminal','_length')]:vals.append(e[(e.tag==tag)&(e.method==m)&(e.k==10)][ctx+suffix+'_concordance'].mean())
   ax.plot([0,1,2],vals,'o-',color=styles[m],label=m)
  ax.set_xticks([0,1,2],['All patterns','No finish','No finish +\nlength bins']);ax.set(ylabel='Held-out pair concordance',title=title,ylim=(.4,.7));ax.axhline(.5,color=GRAY,lw=.7)
 axs[0].legend(fontsize=7,ncol=2);save(fig,'04_terminal_and_length_controls')
 inc=pd.read_csv(O/'feedback_increment_bootstrap.csv');g=inc[(inc.method=='cab')&(inc.context.isin(['task_model','task_harness']))];fig,ax=plt.subplots(figsize=(8,3),layout='constrained');labs=[]
 for i,(_,r) in enumerate(g.iterrows()):
  col=TEAL if r.representation=='feedback_actions' else BLUE;ax.errorbar(r.delta,i,xerr=[[r.delta-r.ci_low],[r.ci_high-r.delta]],fmt='o',color=col,capsize=3);labs.append(str(r.seed)+' / '+r.context.replace('task_','')+(' / ID only' if r.representation=='feedback_id_actions' else ''))
 ax.set_yticks(range(len(labs)),labs);ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=1);ax.set(xlabel='Feedback minus action-only pair concordance (95% task bootstrap)',title='Feedback proxies do not consistently improve diagnostics');save(fig,'05_feedback_increment')
 cases=json.loads((O/'evidence_cases.json').read_text());c=cases[0];fig,axs=plt.subplots(3,1,figsize=(11,4.8),layout='constrained',gridspec_kw={'height_ratios':[1,1,1.2]})
 for ax,which,title,col in [(axs[0],'success','Task success',TEAL),(axs[1],'failure','Task failure',RED)]:
  tl=c[which+'_timeline']
  for x in tl:ax.scatter(x['tool_index'],0,s=25,color={'error':RED,'ok':TEAL}.get(x['feedback'],BLUE),marker='x' if x['feedback']=='error' else 'o')
  ax.set(yticks=[],xlabel='Original tool-span index (linked calls shown)',title=title+': '+c[which]['model']+' / '+c[which]['harness']);ax.title.set_color(col)
 from matplotlib.lines import Line2D
 axs[0].legend(handles=[Line2D([],[],marker='x',ls='',color=RED,label='Explicit error flag'),Line2D([],[],marker='o',ls='',color=TEAL,label='Exit code 0'),Line2D([],[],marker='o',ls='',color=BLUE,label='Feedback without exit status')],loc='upper right',fontsize=7,ncol=3)
 axs[2].axis('off');axs[2].text(0,1,'Same task: django__django-15315; same harness, different models\nSetup attempt: ModuleNotFoundError: No module named \'repro_app\'  [exit 1]\nRevised reproduction: "Assertion failed: f is not in d"           [exit 0]\nAn exit code of zero is execution evidence, not proof the issue was fixed.',va='top',family='DejaVu Sans Mono',fontsize=9);save(fig,'06_raw_evidence_not_root_cause')
 order=pd.read_csv(O/'order_constraint_ablation.csv');fig,ax=plt.subplots(figsize=(7,3),layout='constrained');g=order[order.method=='cab'];yy=np.arange(len(g));ax.errorbar(g.delta,yy,xerr=[g.delta-g.ci_low,g.ci_high-g.delta],fmt='o',capsize=3,color=BLUE);ax.set_yticks(yy,[str(r.seed)+' / '+r.context.replace('task_','') for _,r in g.iterrows()]);ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=1);ax.set(xlabel='Ordered minus count-matched membership concordance',title='Does the fixed library need order? (95% task bootstrap)');save(fig,'07_order_constraint_ablation')
if __name__=='__main__':main()
