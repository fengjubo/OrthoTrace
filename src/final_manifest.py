"""Local audit inventories; no remote publishing or transmission."""
import pathlib,json,hashlib,platform,sys,subprocess
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final'
def entry(p):return dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
 files=set((R/'figures_final').glob('*'))|set((R/'src').glob('final_*.py'))|{R/'src/analyze.py',R/'src/prepare.py',R/'src/phase2_common.py',R/'src/phase2_extract.py',R/'FINAL_RESEARCH_NOTES.md',R/'README.md',R/'configs/final.json',R/'scripts/run_final.sh',R/'scripts/run_explorer.sh',R/'scripts/verify_final.py',R/'scripts/check_explorer_api.py'}
 files.update(p for p in (R/'explorer').rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts)
 inventory=[entry(p) for p in sorted(files) if p.is_file()];(O/'artifact_manifest.json').write_text(json.dumps(inventory,indent=2))
 payload=[entry(p) for p in sorted((R/'explorer').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts];(O/'explorer_payload_inventory.json').write_text(json.dumps(dict(status='local review inventory; not uploaded',total_bytes=sum(x['bytes'] for x in payload),scope='source, real derived metadata/patterns, figures, 27 bounded/redacted snapshots; no original Parquet or original input histories',files=payload),indent=2))
 checks=dict(research_checks='passed; see verification.log',api_checks='passed; see explorer_api_checks.log',frontend_source_checks='passed; see explorer_source_checks.log',browser_visual_and_click_QA='not executed: browser access host unavailable',online_publication='not executed: source export denied by automatic approval; explicit authorization required',runtime_python=sys.version,platform=platform.platform(),node=subprocess.check_output(['node','--version'],text=True).strip())
 (O/'delivery_status.json').write_text(json.dumps(checks,indent=2));print('Inventoried',len(inventory),'files; local Explorer payload',sum(x['bytes'] for x in payload),'bytes')
if __name__=='__main__':main()
