# Retrieval and model comparison

The bundled Act PDF and `mxbai-embed-large` were used throughout. Retrieval evaluation counts the expected sections appearing among the top five selected chunks; this is not an answer-correctness score. The twelve comparison questions were separate from the original 13-question development set, but were inspected during this work and are not a blind final test.

| Set | Before | After |
| --- | --- | --- |
| 12 comparison questions, 17 expected sections | 15/17 (88.2%) | 16/17 (94.1%) |
| Original 13 development questions, 15 expected sections | 14/15 (93.3%) | 14/15 (93.3%) |

The remaining comparison miss was section 21 for the question about rejecting goods for a serious fault. A top-five section hit does not mean that the exact relevant subsection was returned or that the model interpreted it correctly.

Three questions were run through Llama 3.2 and Qwen 3.5 4B with the same passages and non-thinking mode; the full outputs and elapsed times are in `model_comparison.json`. Llama produced no valid page citation on all three cases. Qwen cited pages, but had a malformed combined page citation in one answer and cited sections absent from the retrieved passages in two answers. Manual inspection also found a wrong page reference and a misleading description of service remedies. Citation checks detect formatting, membership and some section-to-page mismatches; they do not verify that a cited passage supports a statement. Qwen's first request took 40.5 seconds including model loading, and later requests took 6.9 and 7.8 seconds; Llama requests took 3.1 to 4.1 seconds. Model loading order and warm-up confound these timings. This sample is not a reliable model benchmark; Qwen is now the default, but both models need careful verification.

Run `python evaluate.py --dataset evaluation_heldout.json` and `python compare_models.py` to repeat. Results vary with model versions, hardware and inference. Review a new independent set and statutory accuracy before relying on either model.
