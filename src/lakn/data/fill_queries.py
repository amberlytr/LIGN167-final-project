# OWNER: 1 (Data) -- reviewed by 2: single-token answers and blank position must match the tokenizers
"""Fill templates with subject/object to form queries (RML-LAMA construction, step 3)."""
# TODO: replace [X]/[Y] with mLAMA subjects/objects, write data/rmllama/{lang}.jsonl
# TODO: keep only facts whose answer is a single token for each model's tokenizer
# TODO: sample the fact subset (e.g. ~50 facts per relation), same facts across all languages
# TODO: decide the record format AMIG's code expects vs. ours
