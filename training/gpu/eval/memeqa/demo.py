"""Replay two archived Figure 5 questions or run the pinned local model on an image."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(PROJECT))
from training.gpu.eval.memeqa.run_memeqa import LABELS, PROMPT, answer, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "predict"])
    parser.add_argument("--model", type=Path, help="Local Qwen3-VL-4B-Instruct snapshot")
    parser.add_argument("--adapter", type=Path, help="Local PEFT checkpoint (omit to use the frozen base)")
    parser.add_argument("--image", type=Path, help="Figure 5 image for the built-in questions, or your own image with custom questions")
    parser.add_argument("--question", help="Custom question for the supplied image")
    parser.add_argument("--options", nargs=4, metavar=("A", "B", "C", "D"),
                        help="Four distinct option texts, in display order")
    parser.add_argument("--device", help="CUDA device for prediction (default: cuda:0)")
    args = parser.parse_args(argv)
    fixture = json.loads((HERE / "figure5.json").read_text(encoding="utf-8"))
    if args.mode == "replay":
        if any(value is not None for value in (args.model, args.adapter, args.image, args.question, args.options, args.device)):
            parser.error("Use predict with model, image, question, or device arguments")
        print(json.dumps({"mode": "archived predictions", "seeds": fixture["seeds"],
                          "arms": fixture["arms"], "examples": fixture["examples"]}, indent=2, ensure_ascii=False))
        return

    if args.model is None or not args.model.is_dir():
        parser.error("predict requires --model pointing to an existing local snapshot directory")
    if args.image is None or not args.image.is_file():
        parser.error("predict requires --image pointing to an existing image")
    if (args.question is None) != (args.options is None):
        parser.error("Provide --question and four --options together")
    image = args.image.resolve()
    if args.question is None:
        if digest(image) != fixture["image_sha256"]:
            parser.error("The built-in questions require the frozen Figure 5 image. Use --question and --options for another image.")
        examples = fixture["examples"]
    else:
        option_texts = [option.strip() for option in args.options]
        if not args.question.strip() or not all(option_texts) or len(set(option_texts)) != 4:
            parser.error("Supply a nonempty question and four distinct, nonempty options")
        examples = [{"question": args.question, "options": args.options}]

    adapter_identity = "frozen base"
    if args.adapter is not None:
        args.adapter = args.adapter.resolve()
        expected = fixture["published_adapter"]
        for name in expected["files"]:
            if not (args.adapter / name).is_file():
                parser.error(f"--adapter requires a checkpoint containing {name}")
        hashes = {name: digest(args.adapter / name) for name in expected["files"]}
        if hashes == expected["files"]:
            adapter_identity = f'{expected["arm"]} seed {expected["seed"]} step {expected["step"]}'
        else:
            adapter_identity = str(args.adapter)

    sys.path[:0] = [str(PROJECT / "code"), str(HERE.parent)]
    from training.gpu.launch import MODEL_ID, MODEL_REVISION, verify_model
    from backend import CudaBackend
    from run_eval import checked_response

    model = args.model.resolve()
    try:
        verify_model(model)
    except (OSError, ValueError) as error:
        parser.error(f"--model must match {MODEL_ID} at {MODEL_REVISION}: {error}")
    backend = CudaBackend(model, args.adapter, image.parent, args.device or "cuda:0")
    backend.prepare()
    for example in examples:
        options = example["options"]
        choices = "\n".join(f"{letter}. {option}" for letter, option in zip(LABELS, options))
        prompt = f'{PROMPT}\n\n{example["question"]}\n{choices}'
        response = checked_response(backend.generate({"image": image.name, "prompt": prompt}))
        letter = answer(response)
        result = {"mode": "live prediction", "model": MODEL_ID, "model_revision": MODEL_REVISION,
                  "adapter": adapter_identity, "image": str(image), "question": example["question"],
                  "options": options, "response": response["text"], "finish_reason": response["finish_reason"],
                  "choice": letter, "selected_text": options[LABELS.index(letter)] if letter else None}
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
