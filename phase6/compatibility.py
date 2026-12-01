"""Narrow, audited migration from the published regional-quota bugfix base."""
from core import *

def migrate_compatible_resume(previous,current,out,here):
    """Allow only the exact released patch, with every scientific input fixed."""
    receipt=Path(here)/'patch_release.json'
    if not receipt.is_file():return False
    release=json.loads(receipt.read_text(encoding='utf-8'))
    if previous.get('code')!=release['previous_code'] or current.get('code')!=release['current_code']:return False
    a={k:v for k,v in previous.items() if k!='code'};b={k:v for k,v in current.items() if k!='code'}
    if a!=b:return False
    out=Path(out);backup=out/'run_manifest.before_regional_fix.json'
    if backup.exists() and json.loads(backup.read_text())!=previous:
        raise ValueError('An incompatible pre-patch backup exists; choose a separate output directory.')
    if not backup.exists():json_write(previous,backup)
    json_write(dict(patch=release['patch'],reason=release['reason'],scientific_inputs_unchanged=True,
        checkpoint_policy='Existing integrity-checked checkpoints retained; only missing runs execute.',
        prior_manifest=backup.name),out/'resume_migration.json')
    return True
