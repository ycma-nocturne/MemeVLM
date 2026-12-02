"""Project the four qualitative review sheets and frozen audit keys to anonymous test labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

RATERS = ('R1', 'R2')
VERDICTS = {'covered', 'not_covered', 'uncertain'}


def project_rows(project, coverage, flags, out):
    keys = project / 'team-handoffs/MemeVLM-Full-Human-Review-2026-11-23/coordinator-only'
    answers = json.loads((keys / 'explanation-key.json').read_text())['cases']
    materials = json.loads((keys / 'material-key.json').read_text())['case_bindings']
    records = [json.loads(line) for line in (project / 'data/study/prepared/reference_records.jsonl').read_text().splitlines()]
    families = sorted(row['family_id'] for row in records if row['split'] == 'test')
    aliases = {family: f'F{i:02d}' for i, family in enumerate(families, 1)}
    has_ocr = {row['family_id'] for row in records if (row['ocr_text'] or '').strip()}
    flagged = {r: {materials[id]['family_id'] for id, value in flags[r].items() if value == 'yes'} for r in RATERS}
    source = project / 'evidence/material-review/r1-r2-audit-2026-11-25/shared-errors-proposed.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        proposals = {(x['case_id'], x['item_id']): x for x in csv.DictReader(stream)
                     if x['phase'] == 'test' and x['field'] == 'check_item' and x['packet'] == 'explanations'}
    held_out = {id: a for id, a in answers.items() if a['phase'] == 'test'}
    assert all(set(coverage[r]) == held_out.keys() and len(flags[r]) == 60 for r in RATERS)
    assert len(held_out) == 240 and len(families) == 40 and len(proposals) == 62
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'review-answers.csv').open('w', newline='', encoding='utf-8') as af, (out / 'review-items.csv').open('w', newline='', encoding='utf-8') as it:
        aw, iw = csv.writer(af, lineterminator='\n'), csv.writer(it, lineterminator='\n')
        aw.writerow(['answer','family','model','condition','ocr_available','r1_hint_flag','r2_hint_flag','proposal_subset','truncated'])
        iw.writerow(['answer','item','dimension','r1','r2','frozen','replay','sensitivity_override'])
        for id, answer in sorted(held_out.items()):
            family = answer['family_id']
            aw.writerow([id, aliases[family], answer['model'].split('/')[-1], answer['condition'], int(family in has_ocr),
                         int(family in flagged['R1']), int(family in flagged['R2']), int(bool(answer['legacy_audit_id'])),
                         int(answer['candidate_truncated'])])
            checklist = answer['checklist_item_ids']
            assert all(set(coverage[r][id]) == checklist.keys() for r in RATERS)
            scores = []
            for rule in ('frozen_score', 'replay_score'):
                score = answer[rule]
                vals = {x['item_id']: x['verdict'] for x in score['items']} if score['status'] == 'ok' else {}
                assert not vals or vals.keys() == set(checklist.values())
                scores.append(vals)
            for item, code in sorted(checklist.items()):
                labels = [coverage[r][id][item] for r in RATERS]
                assert set(labels) <= VERDICTS and code[0] in 'VIKR'
                proposed = proposals.get((id, item))
                if proposed:
                    assert proposed['proposed_value'] in VERDICTS and [proposed['r1_value'], proposed['r2_value']] == labels
                iw.writerow([id, item, code[0], *labels, *(score.get(code, '') for score in scores),
                             proposed['proposed_value'] if proposed else ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--ratings', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    summary = args.project / 'evidence/material-review/r1-r2-audit-2026-11-25/human-audit-summary.json'
    hashes = json.loads(summary.read_text())['raw_forms_sha256']
    coverage, flags = {}, {}
    for rater in RATERS:
        coverage[rater], flags[rater] = {}, {}
        for role in ('explanations', 'materials'):
            name = f'{rater}-{role}-all(1).csv'
            path = args.ratings / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f'Returned file differs from the frozen review: {name}')
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if role == 'materials' and row['field'] == 'hint_leakage':
                        flags[rater][row['case_id']] = row['value']
                    if role == 'explanations' and row['phase'] == 'test' and row['field'] == 'check_item':
                        coverage[rater].setdefault(row['case_id'], {})[row['item_id']] = row['value']
    project_rows(args.project, coverage, flags, args.out)


if __name__ == '__main__':
    main()
