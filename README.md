# Coreference Resolution

This repository contains code for experiments comparing language-specific coreference resolution models and a jointly trained Romance multilingual model, with the pretrained CorPipe 25 system used as an external reference. The encoder-based implementation follows the span-ranking approach of Lee et al. (2017) and builds on the implementation by Joshi et al. (2019): https://github.com/mandarjoshi90/coref.

## Repository structure

| Path | Purpose |
| --- | --- |
| `coref_loader/corefud_to_jsonlines.py` | CorefUD CoNLL-U to JSONLines conversion |
| `coref_loader/corefpt_to_jsonlines.py` | Coref-PT source to JSONLines conversion |
| `coref_loader/ontocorefit_to_jsonlines.py` | OntoCorefIT conversion code; uses fixed input paths |
| `scripts/prepare_corefpt_sentseg.py` | Coref-PT sentence-segmentation preparation |
| `coref_loader/training/main_trainer.py` | Encoder-based training |
| `coref_loader/training/test_metrics.py` | Checkpoint-based metric calculation |
| `predict_conllu.py` | Generate predictions in CoNLL-U |
| `scripts/slurm/` | Recorded SLURM jobs for training, development-set selection, testing, and scoring |
| `requirements.txt` | Declared Python dependencies |

## Dependencies and data

The provided `requirements.txt` declares `torch==2.1.2`, `transformers==4.39.3`, `numpy`, `scipy`, `tqdm`, `sentencepiece`, and `sacremoses`. The original SLURM jobs used a GPU-cluster environment; the package installation procedure was **not validated** in a clean environment during this review.

The experiments cover Coref-PT, Spanish AnCora, Catalan AnCora, French ANCOR, French Democrat, and OntoCorefIT. **The archive does not contain these datasets or their prepared train/development/test files.** They must be obtained separately subject to their release conditions. For the encoder-based loader, data are read from files named `train.jsonlines`, `dev.jsonlines`, and `test.jsonlines` in a specified data directory; a record contains `doc_key`, `sentences`, and, for annotated data, `clusters`. The loader also accepts `speakers`.

### CorefUD CoNLL-U

For an input directory containing `.conllu` files:

```bash
python -m coref_loader.corefud_to_jsonlines \
  --input_dir /path/to/corefud_input \
  --output_dir /path/to/output_dataset \
  --split_name train
```

This produces `/path/to/output_dataset/train.jsonlines`. The converter skips CoNLL-U empty-node rows and multiword-token rows. The caller must provide the appropriate input documents for each split; the converter does **not** create a reproducible train/dev/test partition by itself.

### Coref-PT

The converter expects a source file named `Corref-PT-SemEval.txt` inside `--input_dir`:

```bash
python -m coref_loader.corefpt_to_jsonlines \
  --input_dir /path/to/corefpt_input \
  --output_dir /path/to/output_dataset \
  --split_name train
```

This produces `/path/to/output_dataset/train.jsonlines`.

## Training, prediction, and evaluation: retained experiment records

Training is implemented in `coref_loader/training/main_trainer.py`. The `scripts/slurm/` directory contains the historical commands and environment settings used in the experiments, including the language-specific retrainings and the jointly trained Romance multilingual model with mDeBERTa-v3-base. These scripts require adaptation to the execution environment: they contain cluster-specific paths, job settings, and dependencies on local datasets and cached pretrained encoders.

`predict_conllu.py` contains the CoNLL-U prediction procedure; `coref_loader/training/test_metrics.py` contains model-based metric calculations. Development-set checkpoint and mention-threshold selection is recorded in the SLURM jobs. Final evaluation used MUC, B³, CEAF-e, and CoNLL F1, including calls to an **external CorefUD scorer not included in this repository**.

## Important interpretation and reproducibility limits

- The original CorPipe 25 evaluation scores were retained for comparison with the retrained encoder-based models; a complete CorPipe reproduction pipeline is not included here.
- The original link-level error analysis was not rerun on predictions from the retrained Romance model.
- The corrected Coref-PT experiments used CP1252. The original CorPipe evaluation did not use this corrected representation, so the input conditions are not identical for that comparison.
- GPU memory constraints led to more restrictive multilingual settings and adjustments in some language-specific reruns. The conditions should not be treated as strictly matched controlled experiments.
- The final experimental representations excluded empty nodes, so omitted mentions were not directly evaluated.
- Prepared data, selected checkpoints, pretrained encoder caches, and the external scorer are not packaged with this archive. Complete numerical reproduction cannot be claimed from this archive alone.
- Some historical scripts contain absolute cluster paths and identifiers. Inspect and anonymize repository contents before using them in double-anonymous review. Avoid adding personal account links or institution names to the anonymous copy.

## Attribution

The underlying Joshi et al. (2019) implementation is available at https://github.com/mandarjoshi90/coref and is distributed under Apache License 2.0. See the included `LICENSE` file for the repository's license information.
