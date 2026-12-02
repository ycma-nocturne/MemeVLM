# Qwen3-VL 4B CUDA training

Both profiles fine-tune Qwen3-VL-4B for three epochs with BF16 LoRA. The `chinese` profile uses 98 training rows and 33 validation rows. The `bilingual` profile uses 770 and 193. The exporter includes only training and validation conversations and images. It checks for shared families and identical images against the formal benchmark and the English test split.

## Export training data

Follow the [setup instructions](../../README.md#set-up), then run these commands from the project root with Python 3.12 and Pillow 13.0.0.

```sh
uv venv --python 3.12 .venv-prep
uv pip install --python .venv-prep/bin/python Pillow==13.0.0 numpy==2.5.4
. .venv-prep/bin/activate
python training/bilingual/source/render.py
(cd training/bilingual && shasum -a 256 -c source/manifests.sha256)
python training/source/restore_chinese.py
python data/restore_memebench.py
python training/gpu/prepare_data.py export --profile bilingual --output work/sft-bilingual
```

The English renderer draws 720 PNGs from the bundled scenes and DejaVu fonts. The Chinese renderer draws 128 originals with the bundled Twemoji icons and downloads the pinned Noto CJK font and three MemeXGen examples. The formal study restores the public source images and applies the project edits so the exporter can check for overlap.

The bilingual export should contain 770 training rows and 193 validation rows, with SHA-256 `8c8973952c8eb68367d56673c97ecaf5c1a76e96e0ac1cf094d96e365d8ad2a3`. To restore from authorized local copies, use `restore_chinese.py --font FILE --memexgen-images DIR` and `restore_memebench.py --mirror DIR`. [Twemoji graphics license](../source/twemoji/LICENSE-GRAPHICS) · [MemeXGen image provenance](../source/memexgen-provenance.json) · [Formal study inputs](../../docs/reproduce.md)

When you move the export to a GPU host, keep `images/` and `dataset-manifest.json` with it.

## Prepare a GPU host

Use a Linux x86-64 host with Python 3.12, one visible NVIDIA GPU with native BF16 support, and a CUDA 12.8-compatible driver. As a starting estimate, allow 24 to 32 GB of VRAM, 32 GB of system RAM, and 40 GB of free disk space. Peak VRAM depends on the GPU, driver, and tokenized inputs. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/) · [NVIDIA driver guide](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)

```bash
python3.12 -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/gpu/requirements.txt
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir work/qwen3vl-4b
```

The launcher verifies the weight shards, model config, tokenizer, and processor against the official snapshot. [Qwen revision](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) · [LlamaFactory recipe](https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/examples/train_lora/qwen3vl_lora_sft.yaml)

## Run and resume

```bash
export CUDA_VISIBLE_DEVICES=0
python training/gpu/launch.py train --dataset work/sft-bilingual \
  --model work/qwen3vl-4b --output work/run-bilingual
```

The trainer evaluates and saves a checkpoint after each epoch. It selects the checkpoint with the lowest validation loss. Look in `selected-adapter.json` for the selected PEFT files under `trainer/`.

For the Chinese comparison, export with `--profile chinese --output work/sft-chinese` and train with `--dataset work/sft-chinese --output work/run-chinese`.

To resume a full run, leave its output directory at the original path. The latest checkpoint must contain the adapter, optimizer, scheduler, RNG, and trainer state.

```bash
python training/gpu/launch.py resume --dataset work/sft-bilingual \
  --model work/qwen3vl-4b --output work/run-bilingual
```

Once you have selected the adapter from the full run, score it on the held-out families. [Evaluation guide](eval/README.md)
