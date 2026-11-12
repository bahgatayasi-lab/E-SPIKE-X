"""Link the technical repair to an earlier, unscored source lock, read-only."""
from __future__ import annotations
from pathlib import Path
from common import atomic_json, digest, read_json

IDENTITY_FIELDS = ('scientific_plan', 'historical_target_support_end_ns',
                   'new_sources', 'historical_sources')


def record_repair_provenance(previous_out, new_out):
    previous_out, new_out = Path(previous_out).resolve(), Path(new_out).resolve()
    if previous_out == new_out:
        raise ValueError('The repair must use its own output directory')
    if (previous_out/'RUNNING.lock').exists():
        raise RuntimeError('The earlier campaign has a writer lock; confirm it stopped first')
    # Do not quietly restart a campaign whose new outcomes may already be exposed.
    prior_predictions = list((previous_out/'predictions').rglob('predictions.csv'))
    if prior_predictions or (previous_out/'audit/inference_complete.json').exists():
        raise RuntimeError('Earlier new-month predictions exist. Stop for an exposure/provenance review; do not silently relock.')
    old_lock = previous_out/'audit/source_lock.json'
    new_lock = new_out/'audit/source_lock.json'
    if not new_lock.is_file():
        raise FileNotFoundError('Run the corrected lock stage first')
    new = read_json(new_lock)
    rec = {'technical_release': '0.11.1', 'reason': 'Source-aware historical CSV target identity',
           'earlier_output_modified': False, 'new_month_scores_used_for_repair': False,
           'prior_output': str(previous_out), 'corrected_output': str(new_out),
           'new_source_lock_sha256': digest(new_lock),
           'original_prediction_tolerance_wm2': 0.001}
    if old_lock.exists():
        old = read_json(old_lock)
        changed = [k for k in IDENTITY_FIELDS if old.get(k) != new.get(k)]
        if changed:
            raise ValueError('Sources or scientific plan changed since earlier lock: '+', '.join(changed))
        rec.update(prior_source_lock_sha256=digest(old_lock),
                   identical_fields=list(IDENTITY_FIELDS),
                   prior_code_hashes=old.get('code_hashes'),
                   corrected_code_hashes=new.get('code_hashes'),
                   prior_runtime=old.get('runtime'), corrected_runtime=new.get('runtime'),
                   prior_device=old.get('device'), corrected_device=new.get('device'),
                   runtime_unchanged=old.get('runtime')==new.get('runtime'),
                   status='historical_sources_new_sources_and_scientific_plan_preserved')
    else:
        rec.update(status='no_prior_source_lock_found; corrected_campaign_locked_normally')
    atomic_json(new_out/'audit/repair_provenance.json', rec)
    return rec


if __name__ == '__main__':
    import argparse, json
    p=argparse.ArgumentParser()
    p.add_argument('--previous-out', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    print(json.dumps(record_repair_provenance(a.previous_out,a.out),indent=2))
