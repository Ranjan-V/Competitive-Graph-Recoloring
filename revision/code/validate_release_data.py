"""Read-only release integrity checks: no simulation or observation writes."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent
EXPECTED={
    'scheduler':4608, 'tail':4800, 'matched_a':768, 'matched_b':1152,
    'algorithm':1440, 'exact':26676, 'simulator_checks':24000,
    'completion_common':1152, 'completion_survival':12000,
    'completion_runtime':2304,
}


def records(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def main():
    checked=0;normalized=0
    for line in (REPO/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        if not line.strip():continue
        expected,name=line.split('  ',1);path=(REPO/name).resolve()
        assert path.is_relative_to(REPO.resolve()) and path.is_file(),name
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=expected:
            assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==expected,name
            normalized+=1
        checked+=1
    for name,count in EXPECTED.items():
        rows=records(ROOT/'data'/(name+'.csv'));assert len(rows)==count,(name,len(rows),count)
        if rows and 'id' in rows[0]:assert len({r['id'] for r in rows})==len(rows),name
        if rows and 'censored' in rows[0]:assert not any(r['censored'].lower()=='true' for r in rows),name
        if name=='completion_common':
            assert all(int(r['tau_common'])<=int(r['tau_H'])<=int(r['tau_NE']) for r in rows)
        if name=='completion_runtime':assert all(int(r['timing_version'])==2 for r in rows)
    for name in ['parameter_results.csv','relaxation_replay.csv']:
        frozen=ROOT/'original'/name;assert len(records(frozen))==9600
        historical=REPO/'code'/'outputs'/'data'/name
        assert frozen.read_bytes().replace(b'\r\n',b'\n')==historical.read_bytes().replace(b'\r\n',b'\n')
    summary=json.loads((ROOT/'derived'/'original_summary.json').read_text())
    assert summary['rows']==9600 and summary['zero']==212
    assert abs(summary['mean_old']/summary['mean_gain']-17.30)<.01
    assert summary['mean_combined']==summary['mean_gain']
    config=json.loads((ROOT/'config'/'experiments.json').read_text())
    assert config['revision']['master_seed']==20261203 and config['completion']['master_seed']==20261204
    print(f'PASS: {checked} manifest files, {normalized} Git text-EOL conversions, '
          '10 frozen data tables, original-data equality, and certificate summaries. No experiments rerun.')


if __name__=='__main__':main()
