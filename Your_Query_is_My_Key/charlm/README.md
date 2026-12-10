# charLM (char-level language model)

Run `python run.py --corpus synthetic` with no external data, or
`--corpus real --text_path /path/to/text.txt` for a real corpus.

## Data note (audit L6)

The real-corpus file for `--corpus real` is **not shipped** in this repository (size).
Pass `--text_path` explicitly; run.py now fails fast with a clear error instead of a
confusing one. `--corpus synthetic` needs no external data.
