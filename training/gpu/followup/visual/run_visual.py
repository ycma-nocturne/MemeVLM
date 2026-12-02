"""Evaluate one frozen MemeQA input condition and semantic option order."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

from prepare_visual import digest


LABELS = "ABCD"


def view(case, condition, order, prompt_instruction):
    indices = case["permutation"] if order == "permuted" else list(range(4))
    choices = "\n".join(f"{letter}. {case['options'][i]}" for letter, i in zip(LABELS, indices, strict=True))
    prompt = f"{prompt_instruction}\n\n{case['question']}\n{choices}"
    image = {"correct": case["image"], "wrong": case["wrong_image"], "none": None}[condition]
    return prompt, image, indices


def text_messages(prompt):
    return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]


def generate_text(backend, prompt, policy):
    """Run the same Qwen decoding configuration on a genuinely text-only conversation."""
    from meme_study.reference_backends import token_receipt
    torch = backend.torch
    torch.cuda.synchronize(backend.device)
    start = time.perf_counter()
    inputs = backend.processor.apply_chat_template(
        text_messages(prompt), tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(backend.device)
    if "pixel_values" in inputs or "image_grid_thw" in inputs:
        raise ValueError("Text-only request unexpectedly contains vision tensors")
    with torch.inference_mode():
        generated = backend.model.generate(**inputs, generation_config=backend.generation,
                                           max_new_tokens=policy["max_new_tokens"],
                                           use_model_defaults=policy["use_model_defaults"])
    prompt_ids, = inputs.input_ids.tolist()
    tokens, = generated.tolist()
    if tokens[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Generation lost its input token prefix")
    output_ids = tokens[len(prompt_ids):]
    counts = token_receipt(prompt_ids, output_ids, max_new_tokens=policy["max_new_tokens"],
                           eos_token_ids=policy["generation"]["eos_token_id"])
    text, = backend.processor.batch_decode([output_ids], skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
    return {**counts, "output_token_ids": output_ids, "text": text, "latency_s": time.perf_counter() - start}


def selected_adapter(arm, seed, adapter, selection):
    if arm == "base":
        if seed is not None or adapter is not None or selection is not None:
            raise ValueError("The frozen base uses no seed-specific adapter or selection")
        return None, None
    if seed not in (42, 43, 44) or not adapter or not selection:
        raise ValueError("Use --seed, --adapter and --selection for a trained arm")
    if selection.suffix == ".gz":
        with gzip.open(selection, "rt") as stream:
            record = json.load(stream)["selection"]
    else:
        record = json.loads(selection.read_bytes())
    item = record["checkpoints"][arm][str(seed)]
    hashes = {name: digest(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    if item["adapter"] != hashes:
        raise ValueError(f"Weights do not match {arm}-{seed}, step {item['step']} in the selection receipt")
    return item["step"], hashes


def ensure_record(path, value, write_new):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"Existing run metadata differs: {path}")
    else:
        write_new(path, value)


def evaluate(args):
    code = args.code_root.resolve(strict=True)
    sys.path[:0] = [str(code / "training/gpu/eval"), str(code / "code"), str(code)]
    from backend import CudaBackend, POLICY
    from meme_study import runner
    from meme_study.freeze import _safe_file
    from run_eval import checked_response, write_new
    from training.gpu.eval.memeqa.run_memeqa import PROMPT, answer
    from training.gpu.launch import verify_model

    manifest = json.loads(args.manifest.read_bytes())
    cases = manifest["cases"]
    split = manifest["split"]
    images = args.manifest.resolve().parent
    if args.limit is not None and (args.limit < 1 or split != "dev"):
        raise ValueError("--limit is a development smoke option and must be positive")
    if args.preview:
        if args.preview < 1:
            raise ValueError("--preview must be positive")
        for case in cases[:args.preview]:
            prompt, image, order = view(case, args.condition, args.order, PROMPT)
            msgs = text_messages(prompt)
            if image:
                msgs[0]["content"].insert(0, {"type": "image", "image": str(_safe_file(images, image))})
            print(json.dumps({"id": case["id"], "messages": msgs, "display_to_original": order}, ensure_ascii=False))
        return
    if args.model is None or args.out is None or args.arm is None:
        raise ValueError("Supply --model, --out and --arm for inference")
    step, adapter = selected_adapter(args.arm, args.seed, args.adapter, args.selection)
    model_files = verify_model(args.model)
    name = args.arm if args.seed is None else f"{args.arm}-{args.seed}"
    root = args.out / split / name / args.condition / args.order
    root.mkdir(parents=True, exist_ok=True)
    binding = {"split": split, "arm": args.arm, "seed": args.seed, "step": step, "adapter": adapter,
               "condition": args.condition, "order": args.order, "prompt": PROMPT, "policy": POLICY,
               "model_files": model_files, "manifest_sha256": digest(args.manifest),
               "selection_sha256": digest(args.selection) if args.selection else None}
    if args.condition != "none":
        key = "image" if args.condition == "correct" else "wrong_image"
        expected = {r[key]: r[key + "_sha256"] for r in cases}
        for relative, fingerprint in expected.items():
            if digest(_safe_file(images, relative)) != fingerprint:
                raise ValueError(f"Changed evaluation image: {relative}")

    with runner._run_lock(root):
        path = root / "binding.json"
        ensure_record(path, binding, write_new)
        ledger = root / "responses.jsonl"
        prior = runner._read_lines(ledger)
        if [row["id"] for row in prior] != [r["id"] for r in cases[:len(prior)]]:
            raise ValueError("Incomplete or unordered evaluation ledger")
        pending = cases[len(prior):]
        if args.limit:
            pending = pending[:args.limit]
        if pending:
            backend = CudaBackend(args.model, args.adapter, images, args.device)
            ensure_record(root / "hardware.json", backend.prepare(), write_new)
            for case in pending:
                prompt, image, perm = view(case, args.condition, args.order, PROMPT)
                result = (generate_text(backend, prompt, POLICY) if image is None
                          else backend.generate({"image": image, "prompt": prompt}))
                result = checked_response(result)
                choice = answer(result)
                semantic = LABELS[perm[LABELS.index(choice)]] if choice is not None else None
                runner._append(ledger, {"id": case["id"], "group_id": case["group_id"],
                                       "question_type": case["question_type"], "condition": args.condition,
                                       "order": args.order, "source_image": case["image"], "input_image": image,
                                       "choice": choice, "semantic_choice": semantic, **result})
        recorded = runner._read_lines(ledger)
        if len(recorded) == len(cases):
            completion = {"cases": len(cases), "valid": sum(r["choice"] is not None for r in recorded),
                          "binding_sha256": digest(path), "ledger_sha256": digest(ledger)}
            ensure_record(root / "completion.json", completion, write_new)
        print(f"{name} {args.condition}/{args.order}: {len(recorded)}/{len(cases)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True,
                        help="Submitted implementation tree containing code/ and training/gpu/eval/memeqa/")
    parser.add_argument("--condition", choices=("correct", "wrong", "none"), required=True)
    parser.add_argument("--order", choices=("original", "permuted"), default="original")
    parser.add_argument("--arm", choices=("base", "baseline", "real", "batch4"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44))
    parser.add_argument("--model", type=Path, help="Pinned local Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter", type=Path, help="Selected trainer/checkpoint-STEP directory")
    parser.add_argument("--selection", type=Path, help="Original or fresh selection.json (or compact bundle .gz)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, help="Root for condition-specific run folders")
    parser.add_argument("--limit", type=int, help="Run at most this many new dev generations")
    parser.add_argument("--preview", type=int, help="Print the first N requests; CPU only, no inference")
    evaluate(parser.parse_args())
