MemeVLM project assessment — independent CPU checks, 2026-11-30
Run against the full private project tree (the directory containing training/, evidence/, and team-handoffs/).
Use Python 3.12 or newer. These scripts read the archived project and print results to stdout.

python3 synthetic_audit.py /path/to/MemeVLM
python3 native_option_audit.py /path/to/MemeVLM
python3 pilot_order_audit.py /path/to/MemeVLM

synthetic_audit.py uses Tesseract 5.5.4 with English language data for the full-image OCR check.
Pass --no-ocr after the project path to inspect only the saved VLM predictions.
native_option_audit.py fits its eight-feature option ranker to 256 official training questions.
pilot_order_audit.py checks the predictions of the two pilot models on the same 32 questions.
The three output files record the independent audit run. No model weights or image data are embedded.
