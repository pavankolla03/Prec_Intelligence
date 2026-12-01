# MeMo: how our memory relates, and the export for a GPU run (optional)

[MeMo](../../../third_party/MeMo) (MIT licence) turns a document corpus into a **reflection question-answer (QA) dataset**,
then fine-tunes a compact **Memory model** on it, so the model's *parameters* hold the corpus. At question time an Executive
model asks the Memory model sub-queries. Source: `scripts/pull_third_party.sh` fetches it into `third_party/MeMo`.

## Our memory is the same idea without training

`pi_mvp/memory_notes.py` follows MeMo's steps on **our cases and decision log**, with no fine-tuning:

| MeMo step | Our note builder |
|---|---|
| Fact extraction as QA | direct lesson: one QA per past decision |
| Consolidation | one QA per kind and action, with n, median and range computed in code |
| Verification | self-containment rule (QA must name the kind and the action) |
| Cross-document synthesis | QA comparing actions for the same kind across projects |

The notes live in `var/memory.db` (SQLite, full-text search) and are *retrieved* (`search_memory`), not baked into weights.
That is what keeps the design **deterministic and auditable**: a note has provenance (case ids, projects, step, model, date),
the statistics inside it are computed by code, and you can read, delete or correct a note. A fine-tuned Memory model cannot do that:
a wrong fact is hard to find and remove. This is the **statistical memory** of the product; the numbers that reach a user still come
from the engines and are checked by `grounding.py`.

## Training a MeMo memory model needs GPUs

`third_party/MeMo/sft_training` fine-tunes Qwen2.5-14B-Instruct (full SFT, 2+ GPUs, DeepSpeed ZeRO-2 via `accelerate_config.yaml`;
LoRA variants exist) with `run_sft.sh` / `run_sft_lora.sh` and its own requirements file. Do not attempt this on a laptop.
It is **not part of the MVP**; this folder prepares the data so a future GPU run (a rented node) is a one-command job.

## Export

```bash
# from mvp/, after notes exist (POST /api/memory/build or `search_memory`)
python integrations/memo/export_reflection_qa.py --db var/memory.db --out var/memo_reflection_qa.json
python integrations/memo/export_reflection_qa.py --format jsonl --out var/memo_reflection_qa.jsonl
```

Format (from `sft_training/sft_pipeline.py`): a JSON file `{"qa_pairs_cache": [{"doc_id", "type", "qa_pairs": [{"question", "answer"}]}]}`.
Each pair becomes one chat turn (user = question, assistant = answer). We write one record per memory step; cross-project notes get
`"type": "crossdoc"`, others `"surface"`. Extra keys (kind, action, step, sources, model, created_at) are kept for traceability and ignored by MeMo.
Empty and duplicate questions are dropped. `--format jsonl` writes one pair per line for other trainers.

On the GPU node:

```bash
cd third_party/MeMo/sft_training
accelerate launch --config_file accelerate_config.yaml sft_pipeline.py \
  --data_path /path/to/memo_reflection_qa.json --model_name Qwen/Qwen2.5-14B-Instruct \
  --output_dir /path/to/out --val_split 0.0 --num_train_epochs 3   # other flags: see run_sft.sh
```

## Privacy and licence

- The export contains only note text (aggregated lessons and statistics), never raw rows or personal data. Our notes come from
  synthetic data; if you ever build them from real projects, treat the export file as confidential and train only on infrastructure you control.
- MeMo is MIT licensed (copyright its authors). Qwen2.5 models carry their own licence (the 14B model is Apache-2.0; check the model card for the variant you use).
- Tests: `python -m pytest -q integrations/memo`.
