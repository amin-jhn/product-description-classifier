# Product Description Classifier

An NLP course project that predicts a product category from its description. It compares a sparse TF-IDF implementation, scikit-learn's TF-IDF vectorizer, and pretrained Word2Vec embeddings across classical classifiers.

The four categories are Household, Books, Electronics, and Clothing & Accessories. The notebooks use separate training, validation, and test splits. Both TF-IDF vectorizers learn their vocabulary and weights from the training split.

## Run

Use Python 3.11 and run these commands from the repository root in an activated virtual environment.

~~~sh
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
python -m spacy download en_core_web_sm
jupyter lab
~~~

Place the original headerless course CSV at `data/ecommerceDataset.csv`. The two columns are the category label and the product description. The Word2Vec section also requires the uncompressed pretrained Google News vectors at `data/GoogleNews-vectors-negative300.bin`. The TF-IDF sections run without those vectors.

| Notebook | Experiments |
| --- | --- |
| [Custom TF-IDF and Word2Vec](notebooks/01-custom-tfidf-and-word2vec.ipynb) | Custom sparse TF-IDF, pooled Word2Vec vectors, classifier comparisons, and t-SNE plots |
| [Scikit-learn TF-IDF](notebooks/02-sklearn-tfidf.ipynb) | Library TF-IDF baseline and the same classifier comparisons |

## Recorded test results

| Representation | Classifier | Accuracy | Macro precision | Macro recall |
| --- | --- | ---: | ---: | ---: |
| Custom TF-IDF | Logistic regression | 94.32% | 94.22% | 94.15% |
| Word2Vec | XGBoost | 93.99% | 94.42% | 93.51% |
| Scikit-learn TF-IDF | Ridge classifier | 95.33% | 95.54% | 94.97% |

See the [full metrics](results/test-metrics.csv), the confusion matrices for [custom TF-IDF](results/custom-tfidf-confusion-matrix.png), [Word2Vec](results/word2vec-confusion-matrix.png), and [scikit-learn TF-IDF](results/sklearn-tfidf-confusion-matrix.png), and the [Persian course report](reports/course-report.fa.pdf).
