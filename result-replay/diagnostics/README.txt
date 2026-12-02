Independent CPU checks for the November 30, 2026 assessment

These scripts use the full project archive, including training/, evidence/ and
team-handoffs/. Run them from this directory with Python 3.12 or newer and pass
the path to that archive. Each script prints its results to stdout.

python3 synthetic_audit.py /path/to/MemeVLM
python3 native_option_audit.py /path/to/MemeVLM
python3 pilot_order_audit.py /path/to/MemeVLM

synthetic_audit.py checks saved VLM predictions and runs OCR on the complete
images with Tesseract 5.5.4 and its English language data. Pass --no-ocr after
the project path to check just the saved predictions.

native_option_audit.py fits an eight-feature ranker on the answer options from
256 official training questions. The public checkout can reproduce the ranker's
score with the instructions in ../option-diagnostic/README.md.

pilot_order_audit.py checks how the two pilot models answered the same 32
questions. The three result files here hold the original CPU outputs. Model
weights and source images are stored separately.
