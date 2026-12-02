"""Recompute held-out human coverage, sensitivity analyses, and judge agreement."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'code/meme_study/analysis.py').is_file())
sys.path.insert(0, str(ROOT / 'code'))
from meme_study.analysis import cluster_bootstrap

RATERS = ('r1', 'r2')
DIMENSIONS = ('V', 'I', 'K', 'R')


def load_csv(name):
    with (HERE / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def contrasts(answers, items, sensitivity=False):
    scores = {}
    totals = defaultdict(list)
    for row in items:
        a = answers[row['answer']]
        for rater in RATERS:
            label = row['sensitivity_override'] if sensitivity and row['sensitivity_override'] else row[rater]
            totals[rater, a['model'], a['family'], a['condition'], row['dimension']].append(label == 'covered')
    for key, covered in totals.items():
        scores[key] = sum(covered) / len(covered)
    families = {a['family'] for a in answers.values()}
    ocr = {a['family'] for a in answers.values() if a['ocr_available'] == '1'}
    flagged = {a['family'] for a in answers.values() if a['r1_hint_flag'] == '1' or a['r2_hint_flag'] == '1'}
    complete = {(a['model'], a['family'], a['condition']) for a in answers.values() if a['truncated'] == '0'}
    samples = [('RQ1/ocr_available', ocr, 'image_only', 'ocr_only'),
               ('RQ2/all', families, 'hinted', 'image_only'),
               ('RQ2/exclude_either_direct_hint_flag', families - flagged, 'hinted', 'image_only')]
    if not sensitivity:
        samples.append(('RQ1/both_finished', ocr, 'image_only', 'ocr_only'))
    output = {}
    for name, selected, after, before in samples:
        by_rater = {}
        for rater in RATERS:
            by_rater[rater.upper()] = by_model = {}
            for model in sorted({a['model'] for a in answers.values()}):
                pairs = sorted(f for f in selected if name != 'RQ1/both_finished' or
                               ((model, f, after) in complete and (model, f, before) in complete))
                dims = ('R',) if name == 'RQ1/both_finished' else DIMENSIONS
                differences = {d: [scores[rater, model, f, after, d] - scores[rater, model, f, before, d]
                                   for f in pairs] for d in dims}
                if name.startswith('RQ2/'):
                    differences['R_minus_K'] = [r - k for r, k in zip(differences['R'], differences['K'])]
                by_model[model] = {d: cluster_bootstrap([{'template_group': f, 'difference': delta}
                                                         for f, delta in zip(pairs, deltas)])
                                   for d, deltas in differences.items()}
        output[name] = by_rater
    return output


def agreement(answers, items):
    scopes = {'all_test': set(answers), 'proposal_test': {id for id, a in answers.items() if a['proposal_subset'] == '1'}}
    results = {}
    for scope, ids in scopes.items():
        results[scope] = by_rule = {}
        for rule in ('frozen', 'replay'):
            available = [x for x in items if x['answer'] in ids and x[rule]]
            by_rule[rule] = {'valid_answers': len({x['answer'] for x in available}), 'compared_items': len(available),
                             'matching_items': {r.upper(): sum(x[rule] == x[r] for x in available) for r in RATERS}}
    return results


def matches(actual, expected):
    # Python 3.12 improved summation of floats; allow last-bit differences in effect estimates.
    if isinstance(expected, float):
        return isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-13)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(matches(a, e) for a, e in zip(actual, expected))
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write estimates, intervals and agreement counts as JSON')
    parser.add_argument('--expected', type=Path, help='Frozen human-audit-aggregate.json for verification')
    args = parser.parse_args()
    reference = args.expected or next(p for p in (ROOT/'results/reference-study/human-audit-aggregate.json',
                  ROOT/'deliverables/evidence/reference-study/human-audit-aggregate.json') if p.is_file())
    expected = json.loads(reference.read_text())
    answer_rows = load_csv('review-answers.csv')
    answers = {a['answer']: a for a in answer_rows}
    items = load_csv('review-items.csv')
    if len(answers) != len(answer_rows) or len({(i['answer'], i['item']) for i in items}) != len(items):
        raise ValueError('Duplicate answer or item in held-out ratings')
    raw = contrasts(answers, items)
    finished = raw.pop('RQ1/both_finished')
    sensitivity = {'test_item_rows_overlay': sum(bool(x['sensitivity_override']) for x in items),
                   'effects': contrasts(answers, items, sensitivity=True)}
    judge = agreement(answers, items)
    matched = sum(x['r1'] == x['r2'] for x in items)
    expected_agreement = next(x for x in expected['raw_form_comparison']['agreement']
                              if (x['packet'], x['phase'], x['field']) == ('explanations', 'test', 'check_item'))
    verified = (matches(raw, expected['analysis']['raw_human_effects'])
                and matches(sensitivity, expected['analysis']['ai_assisted_coverage_sensitivity'])
                and (matched, len(items)) == (expected_agreement['agree'], expected_agreement['compared'])
                and all(result == expected['judge_comparison'][scope][rule]
                        for scope, by_rule in judge.items() for rule, result in by_rule.items()))
    if not verified:
        raise ValueError('Replayed results differ from the frozen human audit')
    result = {'analysis': {'raw_human_effects': raw, 'ai_assisted_coverage_sensitivity': sensitivity},
              'judge_comparison': judge, 'held_out_agreement': {'agree': matched, 'compared': len(items)},
              'reasoning_image_minus_ocr_both_finished': finished}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'{len(answers)} answers; raters agree on {matched}/{len(items)} checklist verdicts.')
    for group, dim in [('RQ1/ocr_available', 'R'), ('RQ2/all', 'R_minus_K')]:
        print(group, dim, '(percentage points, 95% family-bootstrap CI)')
        for rater, models in raw[group].items():
            for model, values in models.items():
                e = values[dim]
                lo, hi = e['ci']
                print(f"  {rater} {model}: {100*e['estimate']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] ({e['n_pairs']} families)")
    for rule, counts in judge['all_test'].items():
        print(f"{rule} judge: {counts['valid_answers']}/{len(answers)} valid; {counts['compared_items']} item comparisons per rater.")
    print('All held-out contrasts, both sensitivity analyses, judge agreements, and rater agreement match the archived results.')


if __name__ == '__main__':
    main()
