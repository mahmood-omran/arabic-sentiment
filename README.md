# Arabic Sentiment Classification

Classical machine learning for Arabic sentiment analysis: TF-IDF features over word and character n-grams, three models compared on a public benchmark, with every number below measured by `train.py`.

Built by Mahmoud Omran.

## What it does

`train.py` downloads the LABR book-review corpus, trains a majority-class baseline, a linear SVM and logistic regression, prints how each one scores on the held-out test set, and saves the best model. `predict.py` loads that model and labels one Arabic sentence as `positive` or `negative` with a confidence.

```console
$ python predict.py "الرواية دي جميلة جدا وأسلوب الكاتب رائع، استمتعت بكل صفحة"
positive  confidence 1.000
$ python predict.py "كتاب ممل جدا ومضيعة وقت، لم أستطع إكماله"
negative  confidence 0.999
```

## Dataset

[LABR: Large Arabic Book Reviews](https://github.com/mohamedadaly/LABR) holds 63,257 book reviews from Goodreads, each rated 1 to 5 stars.

- Citation: Mohamed Aly and Amir Atiya, *LABR: A Large-Scale Arabic Book Reviews Dataset*, ACL 2013.
- Split: the dataset's own balanced two-class split. Ratings 1-2 are `negative`, ratings 4-5 are `positive`, rating 3 is dropped. That gives 13,160 training reviews (6,580 per class) and 3,288 test reviews (1,644 per class).
- `train.py` downloads the data into `data/` on first run and the data is not committed here. The LABR repository is licensed GPL-2.0.

## Method

1. Light Arabic normalization: diacritics and tatweel removed, alef variants (`أ إ آ` to `ا`) and alef maqsura (`ى` to `ي`) folded together, so one word is not spread across several features.
2. Features: two TF-IDF blocks combined. Word unigrams and bigrams give 104,791 features, character 2-5 grams inside word boundaries give 126,453, for 231,244 in total. Sublinear term frequency, `min_df` 2 for words and 3 for characters.
3. Models: `DummyClassifier(strategy="most_frequent")` as the baseline, `LinearSVC(C=1)` and `LogisticRegression(C=10)`.
4. Model choice: the training reviews are split 90/10, both candidates are fitted on the 90% and scored by macro F1 on the 10% (`LinearSVC` 0.8222, `LogisticRegression` 0.8237). The winner is refit on all 13,160 training reviews, and that refit model is the one scored on the test set and saved.

## Results

Test set, 3,288 reviews:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.5000 | 0.3333 |
| LinearSVC | 0.8364 | 0.8364 |
| LogisticRegression | 0.8422 | 0.8422 |

LogisticRegression, per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8440 | 0.8394 | 0.8417 | 1,644 |
| positive | 0.8403 | 0.8449 | 0.8426 | 1,644 |

LinearSVC, per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8401 | 0.8309 | 0.8355 | 1,644 |
| positive | 0.8327 | 0.8418 | 0.8373 | 1,644 |

LogisticRegression gets 2,769 of the 3,288 test reviews right and 519 wrong: 264 negative reviews predicted positive and 255 positive predicted negative. The baseline sits at 0.5 accuracy because the test set is balanced, and its macro F1 of 0.3333 is what a model that always answers `negative` scores.

![Confusion matrices for the three models](docs/confusion_matrix.svg)

## How to run

```console
$ python -m pip install -r requirements.txt
$ python train.py      # downloads LABR, trains, prints the metrics, writes models/ and docs/
$ python predict.py "النص العربي هنا"
```

Python 3.10 or newer. `train.py` takes about two minutes on a laptop CPU. It writes the fitted pipeline to `models/arabic_sentiment.joblib` (11 MB) and `predict.py` loads it from there, so run `train.py` once after a fresh clone if that file is missing.

## Files

| File | Purpose |
|---|---|
| `train.py` | Downloads LABR, builds the features, trains and evaluates the three models, saves the model and the confusion matrices |
| `predict.py` | Loads the saved model and scores one sentence |
| `text_normalization.py` | The Arabic normalization used by both training and prediction |
| `models/arabic_sentiment.joblib` | The fitted scikit-learn pipeline plus its label names |
| `docs/confusion_matrix.png`, `docs/confusion_matrix.svg` | Test-set confusion matrices for all three models |
| `.github/workflows/rebuild-model.yml` | Rebuilds the model and the figures on demand from the same data |

## Limitations

- Bag-of-ngrams has no word order and no notion of negation scope, so "not bad at all" is read from its words, not its structure.
- The training data is Modern Standard Arabic book reviews. Egyptian dialect, tweets and short social text look different, and accuracy on them would drop.
- The test set is the published LABR split, so these numbers are comparable with other LABR results, but nothing here is evaluated on out-of-domain text.
- Confidence from `LogisticRegression` is overconfident on clear sentences: 231,244 sparse features with `C=10` push probabilities to 1.000. Read the number as a rough signal, not a calibrated probability.
- Rating 3 is dropped, so the model never sees genuinely mixed reviews.
- No hyperparameter search beyond one dev split, and no error analysis beyond counting the mistakes.
- Character n-grams help with Arabic morphology but make the model file large.

## What a transformer would do better

A pretrained Arabic transformer such as MARBERT, CAMeLBERT or AraBERT reads the sentence in context, so it handles negation, word order and dialect that TF-IDF misses, and it usually needs far less labelled data for the same accuracy. On LABR's two-class split those models report results in the low-to-mid 90s against the 84.2 here. The costs are a GPU for training, a model measured in hundreds of megabytes, and slower inference. The right next step on this project would be to fine-tune MARBERT on the same split and keep this pipeline as the baseline it has to beat.

## Licence

MIT, see `LICENSE`. The LABR data is downloaded at runtime and keeps its own licence.
