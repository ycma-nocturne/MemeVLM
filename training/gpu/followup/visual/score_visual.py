"""Score complete, paired visual-input experiments or replay the frozen full-image comparison."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean, stdev


LETTERS = "ABCD"
ARMS = ("baseline", "real")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_id(rows):
    result = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Missing or duplicate question ID: {key}")
        result[key] = row
    return result


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return by_id(json.loads(line) for line in handle)


@dataclass
class Run:
    choices: dict
    adapter: object
    step: object
    policy: dict
    prompt: str
    model_files: object
    source: str


def native_cohort(native, manifest):
    inputs = jsonl(native / "inputs.jsonl")
    gold = jsonl(native / "gold.jsonl")
    if inputs.keys() != gold.keys():
        raise ValueError("Native input IDs differ from the gold IDs")
    cases = {key: row for key, row in inputs.items() if not row.get("pilot_group", False)}
    labels = {key: gold[key]["answer"] for key in cases}
    if not all(label in tuple(LETTERS) for label in labels.values()):
        raise ValueError("Gold must use exactly one original-order letter")
    if manifest:
        native_manifest_path = native / "manifest.json"
        if digest(native_manifest_path) != manifest["source_manifest_sha256"]:
            raise ValueError("Visual manifest does not reference this native source manifest")
        if digest(native / "gold.jsonl") != read(native_manifest_path)["gold_sha256"]:
            raise ValueError("Native gold differs from the source manifest")
        visual = by_id(manifest["cases"])
        if visual.keys() != cases.keys():
            raise ValueError("Manifest must cover exactly the eligible native questions")
        for key, row in cases.items():
            for field in ("group_id", "question_type", "image", "image_sha256", "question", "options"):
                if visual[key][field] != row[field]:
                    raise ValueError(f"{key}: visual manifest changed native {field}")
        if manifest["source_inputs_sha256"] != digest(native / "inputs.jsonl"):
            raise ValueError("Visual manifest specifies a different native input file")
        # Retain the official source row ordering for the reproducible image bootstrap.
        cases = {key: visual[key] for key in cases}
    return cases, labels


def archived_runs(bundle_path, base_path, native, labels, seeds):
    with gzip.open(bundle_path, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    source = archive["scores"]["cohort"]["sha256"]
    for name in ("inputs.jsonl", "gold.jsonl"):
        if digest(native / name) != source[name]:
            raise ValueError(f"Archive is bound to different native {name}")
    ids = archive["test_ids"]
    if len(ids) != len(labels) or set(ids) != labels.keys():
        raise ValueError("Archive does not cover this question cohort")
    runs = {}
    for arm in ARMS:
        for seed in seeds:
            name = f"{arm}-{seed}"
            record = archive["test"][name]
            binding = record["binding"]
            chosen = archive["selection"]["checkpoints"][arm][str(seed)]
            if (binding["arm"], binding["seed"], binding["step"], binding["adapter"]) != (
                    arm, seed, chosen["step"], chosen["adapter"]):
                raise ValueError(f"Archive binding disagrees with selected checkpoint: {name}")
            if (binding["inputs_sha256"] != source["inputs.jsonl"] or record["completion"]["cases"] != len(ids)
                    or len(record["choices"]) != len(ids) or any(c not in "ABCD-" for c in record["choices"])):
                raise ValueError(f"Invalid archive input binding, denominator or choice: {name}")
            choices = dict(zip(ids, (None if c == "-" else c for c in record["choices"])))
            runs[name] = Run(choices, binding["adapter"], binding["step"], binding["policy"],
                             binding["prompt"], archive["training"][name]["model_files"], str(bundle_path))
    if base_path:
        binding = read(base_path / "binding.json")
        complete = read(base_path / "completion.json")
        if (binding["arm"] != "base" or binding["protocol_sha256"] != source["protocol.json"]
                or digest(base_path / "responses.jsonl") != complete["ledger_sha256"]
                or digest(base_path / "binding.json") != complete["binding_sha256"]):
            raise ValueError("Frozen base comparator does not match its archival receipt")
        rows = jsonl(base_path / "responses.jsonl")
        if rows.keys() != jsonl(native / "inputs.jsonl").keys() or len(rows) != complete["cases"]:
            raise ValueError("Incomplete frozen base ledger")
        runs["base"] = Run({key: rows[key]["choice"] for key in labels}, None, None,
                           binding["generation_policy"], binding["label_prompt"], None, str(base_path))
    return runs


def load_run(directory, cases, manifest_hash, split, arm, seed, condition, order):
    binding = read(directory / "binding.json")
    receipt = read(directory / "completion.json")
    if (digest(directory / "responses.jsonl") != receipt["ledger_sha256"]
            or digest(directory / "binding.json") != receipt["binding_sha256"]):
        raise ValueError(f"{directory}: prediction ledger or binding differs from completion receipt")
    if any(binding[k] != v for k, v in dict(arm=arm, seed=seed, split=split, condition=condition,
                                           order=order, manifest_sha256=manifest_hash).items()):
        raise ValueError(f"{directory}: run does not match the requested inputs")
    rows = jsonl(directory / "responses.jsonl")
    if rows.keys() != cases.keys() or receipt["cases"] != len(cases):
        raise ValueError(f"{directory}: incomplete or extra predictions")
    choices = {}
    for key, row in rows.items():
        case = cases[key]
        expected_image = {"correct": case["image"], "wrong": case["wrong_image"], "none": None}[condition]
        if (row["input_image"], row["source_image"], row["group_id"], row["question_type"],
                row["order"], row["condition"]) != (
                expected_image, case["image"], case["group_id"], case["question_type"], order, condition):
            raise ValueError(f"{directory}/{key}: question, image or experimental condition mismatch")
        label = row["choice"]
        if label is not None and label not in tuple(LETTERS):
            raise ValueError(f"{directory}/{key}: invalid displayed label")
        permutation = case["permutation"] if order == "permuted" else list(range(4))
        if sorted(permutation) != list(range(4)):
            raise ValueError(f"{directory}/{key}: invalid option permutation")
        semantic = LETTERS[permutation[LETTERS.index(label)]] if label is not None else None
        if semantic != row["semantic_choice"]:
            raise ValueError(f"{directory}/{key}: semantic letter disagrees with displayed letter")
        choices[key] = semantic
    return Run(choices, binding["adapter"], binding["step"], binding["policy"], binding["prompt"],
               binding["model_files"], str(directory))


def consistency(runs, labels):
    anchors = {}
    policy = prompt = model_files = None
    for (name, condition, order), run in runs.items():
        if run.choices.keys() != labels.keys() or any(c not in (None, *LETTERS) for c in run.choices.values()):
            raise ValueError(f"{name}/{condition}/{order}: incomplete cohort or malformed choice")
        identity = (run.adapter, run.step)
        if name in anchors and anchors[name] != identity:
            raise ValueError(f"{name}: different model checkpoints across views")
        anchors[name] = identity
        if policy is not None and (policy != run.policy or prompt != run.prompt):
            raise ValueError("Different decoding policy or instructions across views")
        policy, prompt = run.policy, run.prompt
        if run.model_files is not None:
            if model_files is not None and model_files != run.model_files:
                raise ValueError("Different base-model files across visual runs")
            model_files = run.model_files


def metrics(run, cases, labels):
    per_type = defaultdict(list)
    for key, label in labels.items():
        per_type[cases[key]["question_type"]].append(int(run.choices[key] == label))
    accuracy_by_type = {kind: mean(values) for kind, values in per_type.items()}
    correct = sum(map(sum, per_type.values()))
    return {"correct": correct, "questions": len(labels), "valid": sum(x is not None for x in run.choices.values()),
            "accuracy": correct / len(labels), "type_accuracy": accuracy_by_type,
            "type_macro_accuracy": mean(accuracy_by_type.values()), "source": run.source}


def contrast(cases, labels, runs, seeds, terms, order, draws, bootstrap_seed):
    """Each term is a signed (arm, view); all terms/seeds share the same sampled images."""
    totals = defaultdict(lambda: [0, 0])
    seed_numerators = Counter()
    for key, case in cases.items():
        item = totals[case["group_id"]]
        item[0] += 1
        for seed in seeds:
            change = sum(sign * (runs[(f"{arm}-{seed}", view, order)].choices[key] == labels[key])
                         for sign, arm, view in terms)
            item[1] += change
            seed_numerators[seed] += change
    clusters = list(totals.values())
    rng = random.Random(bootstrap_seed)
    samples = []
    for _ in range(draws):
        sampled = rng.choices(clusters, k=len(clusters))
        den, num = map(sum, zip(*sampled))
        samples.append(num / (den * len(seeds)))
    samples.sort()
    return {"delta": sum(seed_numerators.values()) / (len(cases) * len(seeds)),
            "per_seed_delta": {str(s): seed_numerators[s] / len(cases) for s in seeds},
            "ci95": [samples[int(q * (draws - 1))] for q in (.025, .975)]}


def summarize(cases, labels, runs, seeds, conditions, orders, draws=10000, bootstrap_seed=6000):
    consistency(runs, labels)
    result = {"questions": len(labels), "images": len({c["group_id"] for c in cases.values()}),
              "seeds": list(seeds), "bootstrap": {"unit": "original image", "draws": draws, "seed": bootstrap_seed,
              "scope": "conditional on fitted seeds and fixed image/option mapping"}, "orders": {}}
    for order in orders:
        cells, contrasts = {}, {}
        for view in conditions:
            by_name = {name: metrics(run, cases, labels) for (name, cond, ordering), run in runs.items()
                       if (cond, ordering) == (view, order)}
            arms = {}
            for arm in ARMS:
                by_seed = [by_name[f"{arm}-{s}"] for s in seeds]
                arms[arm] = {metric: mean([row[metric] for row in by_seed])
                             for metric in ("accuracy", "type_macro_accuracy")}
                arms[arm]["accuracy_seed_sd"] = stdev(row["accuracy"] for row in by_seed) if len(seeds) > 1 else None
            cells[view] = {"per_run": by_name, "by_arm": arms}
            contrasts[f"real_minus_baseline_{view}"] = contrast(
                cases, labels, runs, seeds, [(1, "real", view), (-1, "baseline", view)], order, draws, bootstrap_seed)
        for other in ("wrong", "none"):
            if "correct" in conditions and other in conditions:
                terms = [(1, "real", "correct"), (-1, "baseline", "correct"),
                         (-1, "real", other), (1, "baseline", other)]
                contrasts[f"gain_correct_minus_{other}"] = contrast(
                    cases, labels, runs, seeds, terms, order, draws, bootstrap_seed)
        result["orders"][order] = {"conditions": cells, "contrasts": contrasts}
    if set(orders) == {"original", "permuted"}:
        stability = {}
        for (name, cond, order), first in runs.items():
            if order != "original":
                continue
            second = runs[(name, cond, "permuted")]
            valid = [key for key in labels if first.choices[key] is not None and second.choices[key] is not None]
            stability[f"{name}/{cond}"] = {"questions": len(labels), "both_valid": len(valid),
                                          "same_semantic_answer": sum(first.choices[k] == second.choices[k] for k in valid)}
        result["semantic_order_agreement"] = stability
    return result


def paper_table(result):
    lines = [f"{result['questions']} questions on {result['images']} images; paired training seeds " +
             ", ".join(map(str, result["seeds"])) + ".", "",
             "| Order | Image condition | Mixed (%) | Native (%) | Native gain, pp (95% CI) | Mixed / native macro (%) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for order, data in result["orders"].items():
        for cond, cell in data["conditions"].items():
            control, native = (cell["by_arm"][a] for a in ARMS)
            delta = data["contrasts"][f"real_minus_baseline_{cond}"]
            lo, hi = (100 * v for v in delta["ci95"])
            lines.append(f"| {order} | {cond} | {100*control['accuracy']:.2f} | {100*native['accuracy']:.2f} | "
                         f"{100*delta['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                         f"{100*control['type_macro_accuracy']:.2f} / {100*native['type_macro_accuracy']:.2f} |")
    for order, data in result["orders"].items():
        for name, delta in data["contrasts"].items():
            if name.startswith("gain_correct_minus_"):
                lo, hi = (100 * v for v in delta["ci95"])
                lines.extend(["", f"{order}, {name}: {100*delta['delta']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]."])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True, help="Directory with inputs.jsonl and gold.jsonl")
    p.add_argument("--archive", type=Path, help="Historical compact-results.json.gz for correct/original runs")
    p.add_argument("--base-run", type=Path, help="Optional archived native-runs/base (requires --archive)")
    p.add_argument("--include-base", action="store_true", help="Also read fresh frozen-base runs")
    p.add_argument("--manifest", type=Path, help="Visual manifest used by run_visual.py")
    p.add_argument("--runs", type=Path, help="Visual runner output root")
    p.add_argument("--conditions", choices=("correct", "wrong", "none"), nargs="+", default=["correct"])
    p.add_argument("--orders", choices=("original", "permuted"), nargs="+", default=["original"])
    p.add_argument("--seeds", choices=(42, 43, 44), type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--output", type=Path, help="Write JSON to this file, otherwise stdout")
    p.add_argument("--table", type=Path, help="Also write a Markdown table")
    args = p.parse_args()
    if any(len(x) != len(set(x)) for x in (args.seeds, args.conditions, args.orders)):
        p.error("Duplicate seeds, conditions or orders")
    if bool(args.manifest) != bool(args.runs) or (args.base_run and not args.archive):
        p.error("--manifest and --runs belong together; --base-run requires --archive")
    try:
        manifest = read(args.manifest) if args.manifest else None
        cases, labels = native_cohort(args.native, manifest)
        archives = archived_runs(args.archive, args.base_run, args.native, labels, args.seeds) if args.archive else {}
        subjects = [(f"{arm}-{seed}", arm, seed) for arm in ARMS for seed in args.seeds]
        if args.base_run or args.include_base:
            subjects.append(("base", "base", None))
        runs = {}
        manifest_hash = digest(args.manifest) if args.manifest else None
        for name, arm, seed in subjects:
            for condition in args.conditions:
                for order in args.orders:
                    if name in archives and (condition, order) == ("correct", "original"):
                        run = archives[name]
                    else:
                        if not args.runs:
                            raise ValueError(f"Missing --runs and --manifest for {name}/{condition}/{order}")
                        split = manifest["split"]
                        directory = args.runs / split / name / condition / order
                        run = load_run(directory, cases, manifest_hash, split, arm, seed, condition, order)
                    runs[(name, condition, order)] = run
        result = summarize(cases, labels, runs, args.seeds, args.conditions, args.orders)
        result["native_inputs_sha256"] = digest(args.native / "inputs.jsonl")
        result["visual_manifest_sha256"] = manifest_hash
        output = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
        if args.table:
            args.table.write_text(paper_table(result), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as err:
        p.exit(2, f"error: {err}\n")


if __name__ == "__main__":
    main()
