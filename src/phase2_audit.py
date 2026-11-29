from phase2_common import *
import pyarrow.parquet as pq

def main():
 df=load();groups=[]
 for identity in ['legacy_model','model']:
  for cols in [['task_group',identity,'harness'],['task_group',identity],['task_group','harness'],['task_group']]:
   a=df.groupby(cols).success.agg(['size','nunique']);groups.append(dict(identity=identity,context='+'.join(cols),groups=len(a),repeated=int(sum(a['size']>1)),mixed=int(sum(a['nunique']==2)),mixed_rows=int(a.loc[a['nunique']==2,'size'].sum())))
 pd.DataFrame(groups).to_csv(O/'matching_feasibility.csv',index=False)
 df[df.model_mismatch][['session_id','task_group','benchmark','legacy_model','model','model_from_config','full_source_file','full_row_group','full_row_in_group']].to_csv(O/'model_identity_disagreements.csv',index=False)
 # All 318 frozen historical candidates: original observable sequences, corrected contexts.
 old=pd.read_csv(R/'results/patterns_discovery.csv');pats=[(r.family,tuple(r.pattern.split(' > '))) for _,r in old.iterrows()];X=membership(df.fine.tolist(),pats);s,_,_=evaluate_patterns(df,X);s.insert(0,'pattern',old.pattern);s.insert(0,'family',old.family);s.to_csv(O/'legacy_318_context_audit.csv',index=False)
 # Same candidate strings, role-aware full-corpus sequence. Descriptive audit, not discovery.
 Y=membership(df.agent_actions.tolist(),pats);v,_,_=evaluate_patterns(df,Y);v.insert(0,'pattern',old.pattern);v.insert(0,'family',old.family);v.to_csv(O/'legacy_318_role_corrected_audit.csv',index=False)
 (O/'pattern_audit_counts.json').write_text(json.dumps(dict(original_sequence=dict(s.audit_status.value_counts()),role_corrected=dict(v.audit_status.value_counts()),presence_changed=int(np.sum(X!=Y)),model_mismatch=int(df.model_mismatch.sum())),indent=2,default=int))
 # Tool feedback evidence quality: split summaries by benchmark/harness/link type.
 tools=pd.DataFrame(map(json.loads,(D/'tools.jsonl').open()));tools=tools.merge(df[['session_id','benchmark','harness','model']],on='session_id',validate='many_to_one')
 tools.groupby(['benchmark','harness']).agg(tool_spans=('span_id','size'),result_present=('result_present','mean'),id_linked=('link',lambda x:np.mean(x=='id')),any_linked=('link',lambda x:np.mean(x!='unmatched')),argument_present=('arguments',lambda x:np.mean(x.notna())),errors=('feedback',lambda x:sum(x=='error')),explicit_ok=('feedback',lambda x:sum(x=='ok')),repeated=('repeated','sum'),adjusted=('adjusted','sum'),explicit_recovery=('recovery_explicit_ok','sum')).to_csv(O/'feedback_quality.csv')
 df.groupby('benchmark')[['agent_chats','agent_calls','tools','linked_tools','id_linked_tools','unmatched_calls','model_mismatch']].sum().to_csv(O/'extraction_coverage.csv')
 (O/'feedback_counts.json').write_text(json.dumps(dict(tools=len(tools),by_link=dict(tools.link.value_counts()),by_feedback=dict(tools.feedback.value_counts()),repeated=int(tools.repeated.sum()),adjusted=int(tools.adjusted.sum()),explicit_recovery=int(tools.recovery_explicit_ok.sum()),observed_recovery=int(tools.recovery_observed.sum())),indent=2,default=int))
 linked=tools[tools.link!='unmatched']
 (O/'linked_argument_audit.json').write_text(json.dumps(dict(linked=len(linked),arguments_missing=int(linked.arguments.isna().sum()),result_unrecoverable_flag=int(linked.result_unrecoverable.isin([True,'true']).sum()),missing_with_repeat=int((linked.arguments.isna()&linked.repeated).sum())),indent=2))
 # Directly audit what role was retained in chat-only rows with identity discrepancies.
 wanted=set(df.loc[df.model_mismatch,'session_id']);rolecounts=collections.Counter();perrow=[]
 cols=['session_id','spans.list.element.attributes.gen_ai.output.messages']
 for f in sorted((R/'data/raw').glob('*.parquet')):
  pf=pq.ParquetFile(f)
  for rg in range(pf.num_row_groups):
   ids=pf.read_row_group(rg,columns=['session_id']).column(0).to_pylist()
   if not wanted.intersection(ids):continue
   for r in pf.read_row_group(rg,columns=cols).to_pylist():
    if r['session_id'] not in wanted:continue
    c=collections.Counter()
    for sp in r['spans']:
     for m in json.loads(sp['attributes'].get('gen_ai.output.messages') or '[]'):c[m.get('role','unknown')]+=1
    perrow.append(dict(session_id=r['session_id'],**c));rolecounts.update(c)
 pd.DataFrame(perrow).fillna(0).to_csv(O/'legacy_role_check.csv',index=False)
 print('strict corrected groups',groups[4],'; legacy roles',rolecounts,flush=True)
if __name__=='__main__':main()
