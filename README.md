# Coreference Resolution

This repository contains the code used for the experiments presented in *Coreference in Context: Portuguese Evaluation of Multilingual and Monolingual Models*.

The experiments compare language-specific coreference resolution models, a jointly trained Romance multilingual model, and the pretrained CorPipe 25 system.

## Implementation

The encoder-based coreference resolution implementation follows the span-ranking approach of Lee et al. (2017) and is based on the publicly available BERT-based implementation by Joshi et al. (2019):

https://github.com/mandarjoshi90/coref

The original implementation is distributed under the Apache License 2.0 license. The code was adapted for the datasets, pretrained encoders, training configurations, prediction pipeline, and evaluation procedures used in the experiments.

## Datasets

The experiments use six datasets across five Romance languages:

- Coref-PT — Portuguese
- Spanish AnCora — Spanish
- Catalan AnCora — Catalan
- French ANCOR — French
- French Democrat — French
- OntoCorefIT — Italian

The datasets are divided into training, development, and test splits. The Romance multilingual experiment combines the training splits, while development and test data remain separated by dataset.

## Data preparation

The encoder-based experiments use data converted to the JSONLines format expected by the coreference model. Predictions are evaluated using corresponding CoNLL-U representations and the CorefUD scorer.

For the corrected Coref-PT experiments, the source data were decoded using CP1252. Empty nodes were not included in the final experimental representations.

## Training and evaluation

The language-specific models use pretrained Transformer encoders for their respective languages. The jointly trained Romance multilingual model uses mDeBERTa-v3-base.

Model checkpoints and mention thresholds are selected using development-set performance. Evaluation uses MUC, B³, CEAF-e, and CoNLL F1.

The Romance multilingual experiment uses restricted sequence and candidate limits because of GPU memory constraints. These settings should be considered when interpreting model comparisons.

## Reproducing the experiments

Execution instructions must be provided for the following steps:

1. Installing the required dependencies.
2. Obtaining and preparing the datasets.
3. Running language-specific training.
4. Running Romance multilingual training.
5. Generating predictions with the selected checkpoints.
6. Evaluating predictions using the CorefUD scorer.

The exact commands, configuration files, dependency versions, and required paths must be verified against the repository before these instructions can be completed.

## Limitations

The original CorPipe evaluation results were retained for comparison with the retrained encoder-based models. The prediction-level error analysis also uses predictions from the original Romance multilingual model rather than its retrained version.

Computational restrictions required configuration adjustments for some experiments, and the final test representations do not support direct evaluation of coreference involving omitted mentions.
