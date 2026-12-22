# spark-ling-water-loo

Movie review classifier with Naive Bayes and Spark, written from scratch without Spark's built-in classifier.

[Report](docs/report.pdf)

CS651, University of Waterloo, 2024

## What This Does

Two Spark jobs:

- [TrainNaiveBayes](src/main/scala/TrainNaiveBayes.scala): Computes class priors and word-conditional probabilities from training data, writing model artifacts to the model directory.
- [ApplyNaiveBayes](src/main/scala/ApplyNaiveBayes.scala): Loads the saved model, scores test documents, and outputs per-class probabilities.

Preprocessing is a Spark ML Pipeline (tokenization → stopword removal → count vectorization) fit on training data, serialized, and reloaded at inference time to keep the vocabulary consistent between splits.

## Technical Decisions

**Single-pass RDD aggregation**
Rather than scanning the training data three separate times, a single `flatMap` emits all three key types in one pass: document counts tagged `"label"`, total word counts tagged `"totalWords"`, and per-word counts tagged `"word"`. One `reduceByKey` aggregates everything. The result is `.cache()`d since it's filtered three times downstream. One shuffle instead of three.

**Broadcast variables in both phases**
During training, `totalWordsPerClass` is broadcast to all executors so Laplace-smoothed conditional probabilities are computed locally without driver round-trips. At inference time, model files are read from the saved directory and collected into driver maps before scoring. Priors and total word counts are read through broadcast variables inside the scoring `map`; the conditional-probability map is captured directly by the task closure.

**Log-space arithmetic and log-sum-exp normalization**
Scores accumulate in log-space to avoid underflow on long reviews. At output time, the log-sum-exp trick is applied: subtract the max log-score, exponentiate, then normalize by the sum. This gives a probability per class instead of only a label.

**Laplace smoothing at the inference floor**
Words present in the test vocabulary but unseen for a given class during training fall back to `1.0 / (totalWords + vocabSize)`, providing an additive smoothing floor. A hard zero would collapse the entire log-sum for that document.

**Serialized ML Pipeline**
The preprocessing pipeline is fit once on training data and saved. Reloading the same fitted model for the test set locks in vocabulary boundaries and stopword decisions. Without this, tokenization can silently diverge between train and test.

## Build and Run

```bash
mvn package
```

Split the dataset:
```bash
python src/main/python/split_dataset.py \
  --input data/imdb.csv \
  --train_output data/train.csv \
  --test_output data/test.csv
```

Train:
```bash
spark-submit --class TrainNaiveBayes target/sentiment-analysis-1.0.jar \
  --input data/train.csv --model model/ --vocab 5000
```

Apply:
```bash
spark-submit --class ApplyNaiveBayes target/sentiment-analysis-1.0.jar \
  --input data/test.csv --model model/ --output predictions/
```

Evaluate:
```bash
python src/main/python/evaluate_predictions.py --dir predictions/
```

## Dependencies

| Dependency | Version |
|---|---|
| Apache Spark (core, SQL, MLlib) | 2.3.1 |
| Scala | 2.11.8 |
| Scallop (CLI parsing) | 3.1.5 |
| Bespin | 1.0.4 |
