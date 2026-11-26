# Book Review Sentiment Analysis

An ISY503 project that classifies English Amazon book reviews as positive or negative using a neural network trained on the Books category of the Multi-Domain Sentiment Dataset.

## Run the app

The app was tested with Python 3.10 on macOS (x86_64). From the project folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the Local URL printed in the terminal, enter a review in English, and click **Analyse**. The app displays **Positive review** or **Negative review**.

## Training and evaluation

`A3.ipynb` contains the data preparation, training, and evaluation. To rerun it in Colab, upload the [dataset archive from Johns Hopkins University](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html) when the notebook prompts for it.

The selected model classified 144 of 196 held-out reviews correctly (73.5% accuracy). It also classified six of eight manually written examples correctly. The model averages word embeddings, which limits its ability to account for word order and context.

`book_sentiment.keras` contains the trained model and its vocabulary. An unused `quantization_config` setting was removed for compatibility with the tested Keras version. The trained weights and vocabulary were preserved.
