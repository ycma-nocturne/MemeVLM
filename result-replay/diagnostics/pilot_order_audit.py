"""Compare two archived orderings of the same 32 native MemeQA items (standard library).
Usage: python3 /tmp/pilot_order_audit.py /absolute/path/to/MemeVLM
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ledger(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    indexed = {row['id']: row for row in rows}
    assert len(indexed) == len(rows)
    return indexed


def canonical_jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode()


def pilot_rank(tag, *fields):
    return sha256(json.dumps([6000, tag, *fields], ensure_ascii=False).encode()).hexdigest()


def reconstruct(pilot, frozen, source_rows, manifest):
    """Recreate archived bytes from the provenance roster, upstream options and frozen slots."""
    gold = ledger(pilot / 'gold.jsonl')
    rows = []
    for record in manifest['sample_provenance']:
        item = source_rows[record['source_question_id']]
        key = record['id']
        correct = item['answer_key']
        distractors = sorted((i for i in range(4) if i != correct),
                             key=lambda i: pilot_rank('wrong-slot', item['id'], i))
        distractors.insert('ABCD'.index(gold[key]['answer']), correct)
        options = [item['options'][i] for i in distractors]
        numbered = '\n'.join(f'{letter}. {option}' for letter, option in zip('ABCD', options))
        suffix = {'JPEG': '.jpg', 'PNG': '.png'}[record['image_format']]
        rows.append({'id': key, 'source_image': item['img'], 'image': f'images/{key}{suffix}',
                     'image_sha256': record['image_sha256'], 'question': item['question'],
                     'options': options, 'prompt': (f'{item["question"]}\n\n{numbered}\n\n'
                                 'Answer with exactly one uppercase choice letter from A, B, C, and D.')})
    assert sha256(canonical_jsonl(rows)).hexdigest() == frozen['inputs_sha256'] == manifest['inputs_sha256']
    return {r['id']: r for r in rows}, gold


def answer(entry):
    assert entry['finish_reason'] == 'stop'
    choice = entry['choice']
    assert choice in 'ABCD' and len(choice) == 1
    assert json.loads(entry['text']) == {'answer': choice}
    return choice


def main(project):
    handoffs = project / 'team-handoffs'
    old = handoffs / 'MemeVLM-Final-2026-11-22/evidence'
    pilot = old / 'memeqa'
    expanded = handoffs / 'MemeVLM-Full-2026-11-22/evidence/final-expansion'
    original = read(pilot / 'freeze.json')
    original_scores = read(pilot / 'scores.json')
    protocol = read(expanded / 'protocol.json')
    inherited = old / 'english-4b/evaluation/freeze.json'
    prior = read(inherited)
    assert digest(inherited) == original['same_4b_as_english_freeze_sha256'] == protocol['prior_freeze_sha256']
    assert digest(pilot / 'freeze.json') == original_scores['freeze_sha256']
    assert digest(pilot / 'run_memeqa.py') == original['runner_sha256']
    assert digest(expanded / 'run_native.py') == protocol['code']['run_native.py']
    # Both generation loops explicitly construct this actual prompt; neither passes the input row's prompt field.
    runtime_prompt = '''prompt = f'{PROMPT}\\n\\n{case["question"]}\\n{choices}' '''
    render_options = '''choices = "\\n".join(f"{letter}. {option}" for letter, option in zip(LABELS, case["options"]))'''
    generation = '''backend.generate({"image": case["image"], "prompt": prompt})'''
    for path in (pilot / 'run_memeqa.py', expanded / 'run_native.py'):
        implementation = path.read_text()
        assert all(part.strip() in implementation for part in (runtime_prompt, render_options, generation))
    assert digest(pilot / 'selection-manifest.json') == original['selection_manifest_sha256']
    assert digest(pilot / 'gold.jsonl') == original['gold_sha256']
    for filename, field in [('inputs.jsonl', 'inputs_sha256'), ('gold.jsonl', 'gold_sha256'),
                            ('manifest.json', 'manifest_sha256')]:
        assert digest(expanded / 'native' / filename) == protocol['native'][field]
    source_path = project / 'data/memeqa-sources/memeqa-test.json'
    manifest = read(pilot / 'selection-manifest.json')
    assert digest(source_path) == manifest['source_annotations']['sha256']
    source_rows = {record['id']: record for record in read(source_path)}
    old_inputs, old_gold = reconstruct(pilot, original, source_rows, manifest)
    new_inputs = ledger(expanded / 'native/inputs.jsonl')
    new_gold = ledger(expanded / 'native/gold.jsonl')
    matches = {r['pilot_case_id']: r['id'] for r in new_inputs.values() if r['pilot_question']}
    assert len(matches) == len(old_inputs) == 32 and matches.keys() == old_inputs.keys()
    reordered, new_position = set(), set()
    for old_id, new_id in matches.items():
        before, after = old_inputs[old_id], new_inputs[new_id]
        assert before['image_sha256'] == after['image_sha256'] and before['question'] == after['question']
        assert before['source_image'] == after['source_image'] and set(before['options']) == set(after['options'])
        old_letter, new_letter = old_gold[old_id]['answer'], new_gold[new_id]['answer']
        assert before['options']['ABCD'.index(old_letter)] == after['options']['ABCD'.index(new_letter)]
        if before['options'] != after['options']:
            reordered.add(old_id)
        if old_letter != new_letter:
            new_position.add(old_id)
    result = {'items': len(matches), 'order_changed': len(reordered), 'gold_position_changed': len(new_position),
              'arms': {}}
    stability = {}
    for arm, name in [('base', 'base'), ('adapter', 'bilingual-42')]:
        run = expanded / 'native-runs' / name
        binding, completion = read(run / 'binding.json'), read(run / 'completion.json')
        assert digest(run / 'binding.json') == completion['binding_sha256']
        assert digest(expanded / 'protocol.json') == binding['protocol_sha256']
        assert binding['generation_policy'] == original['policy'] == prior['policy']
        assert binding['label_prompt'] == original['prompt']
        assert read(run / 'hardware.json') == completion['hardware'] == original_scores['hardware']
        if name == 'bilingual-42':
            assert binding['adaptation']['adapter_sha256'] == prior['training']['adapter_sha256']
            assert binding['adaptation']['selected_receipt_sha256'] == prior['training']['selected_adapter_receipt_sha256']
        else:
            assert binding['adaptation'] is None
        assert digest(pilot / f'{arm}.jsonl') == original_scores['ledger_sha256'][arm]
        assert digest(run / 'responses.jsonl') == completion['ledger_sha256']
        initial, later = ledger(pilot / f'{arm}.jsonl'), ledger(run / 'responses.jsonl')
        stable = set()
        outcomes = Counter()
        for old_id,new_id in matches.items():
            before, after = answer(initial[old_id]), answer(later[new_id])
            if old_inputs[old_id]['options']['ABCD'.index(before)] == new_inputs[new_id]['options']['ABCD'.index(after)]:
                stable.add(old_id)
            outcomes[before == old_gold[old_id]['answer'], after == new_gold[new_id]['answer']] += 1
        stability[arm] = stable
        result['arms'][name] = {'correct_pilot':sum(v for (u,_),v in outcomes.items() if u),
                                'correct_expanded_on_pilot':sum(v for (_,w),v in outcomes.items() if w),
                                'same_semantic_reordered':len(stable & reordered),
                                'same_semantic_unchanged':len(stable - reordered),
                                'wrong_to_right':outcomes[False,True], 'right_to_wrong':outcomes[True,False]}
    result['both_arms_same_semantic_among_reordered'] = len(stability['base'] & stability['adapter'] & reordered)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    main(parser.parse_args().project.resolve())
