# OWNER: 1 (Data)
"""Generate paraphrased cloze templates per language with Claude (RML-LAMA construction, step 1-2).

Paper recipe (Cao et al. 2024, Sec. IV-A): combine the English ParaRel paraphrases of a
relation template with the mLAMA template in the target language, and ask Claude to
produce paraphrases in the target language. Regenerate low-quality outputs with feedback.
"""
# TODO: load mLAMA templates per language and ParaRel English paraphrases per relation
# TODO: restrict to the 8 relations used in the paper
# TODO: prompt Claude, save to data/templates/{lang}.json
# TODO: export a sample for hand-checking; record who checked what
