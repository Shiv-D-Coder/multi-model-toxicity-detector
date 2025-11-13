# Open Source Hate Speech Detection Models

A comprehensive evaluation and comparison of multiple open-source hate speech detection models using Hugging Face Transformers. This project tests various pre-trained models on a dataset of sentences to detect and classify hate speech, toxicity, and offensive content.

## 📋 Overview

This project evaluates and compares multiple state-of-the-art hate speech detection models from Hugging Face. It processes sentences through different models and aggregates the results for comparative analysis.

## ✨ Features

- **Multiple Model Evaluation**: Tests 5+ different hate speech detection models
- **Comparative Analysis**: Aggregates results from all models into a single CSV file
- **GPU/CPU Support**: Automatically detects and uses available hardware
- **Model Persistence**: Option to save models locally for offline use
- **Easy Integration**: Simple pipeline-based implementation using Hugging Face Transformers

## 🤖 Models Evaluated

1. **Facebook RoBERTa Hate Speech** (`facebook/roberta-hate-speech-dynabench-r4-target`)
   - Detects hate speech vs. non-hate content
   - Trained on Dynabench R4 dataset

2. **Cardiff NLP Twitter RoBERTa Hate** (`cardiffnlp/twitter-roberta-base-hate-latest`)
   - Specialized for Twitter/social media content
   - Multilingual hate speech detection

3. **KoalaAI Hate Speech Detector** (`KoalaAI/HateSpeechDetector`)
   - General-purpose hate speech detection

4. **Cardiff NLP Twitter Offensive** (`cardiffnlp/twitter-roberta-base-offensive`)
   - Detects offensive language in social media context

5. **Toxigen RoBERTa** (`tomh/toxigen_roberta`)
   - Toxicity detection model
   - Trained on ToxiGen dataset

## 📦 Requirements

- Python 3.8+
- PyTorch (CPU or CUDA-enabled)
- Transformers (Hugging Face)
- Pandas

## 🚀 Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install torch transformers pandas
```

3. Prepare your data file:
   - Create a `data.json` file with the following structure:
   ```json
   {
     "sentences": [
       "Your sentence 1 here",
       "Your sentence 2 here",
       ...
     ]
   }
   ```

## 💻 Usage

### Running the Notebook

1. Open `Open_Source_Hate_speech_Models.ipynb` in Jupyter Notebook or Google Colab

2. Execute cells in order:
   - **Cell 1**: Install required libraries
   - **Cell 2-4**: Check CUDA availability (optional)
   - **Cell 5**: Load data from `data.json`
   - **Cell 6-10**: Run each model evaluation
   - **Cell 11**: Merge results and save to CSV
   - **Cell 12**: Save models locally (optional)
   - **Cell 13**: Test individual models

### Output

The notebook generates:
- **Individual DataFrames**: Results from each model (`df_hate`, `df_multi`, `df_xmemes`, `df_twitter`, `df_toxigen`)
- **Combined CSV**: `toxicity_results_all_models.csv` containing all model predictions
- **Local Model Files**: Saved models in respective directories (if Cell 12 is executed)

### CSV Output Format

The final CSV contains columns:
- `sentence`: Original input sentence
- `facebook_label`, `facebook_score`: Facebook model predictions
- `cnerg_label`, `cnerg_score`: Cardiff NLP model predictions
- `xmemes_label`, `xmemes_score`: KoalaAI model predictions
- `twitter_label`, `twitter_score`: Twitter offensive model predictions
- `toxigen_label`, `toxigen_score`: Toxigen model predictions

## 🔧 Configuration

### Device Selection

The notebook automatically detects available hardware:
- Uses GPU (CUDA) if available
- Falls back to CPU if GPU is not available

To force CPU usage, set `device=-1` in the pipeline initialization.

### Model Customization

You can easily add or remove models by:
1. Adding a new pipeline initialization cell
2. Running inference on your sentences
3. Merging results in the final aggregation cell


## 📝 Notes

- First-time model downloads may take time depending on your internet connection
- Models are cached locally after first download
- Some models may require Hugging Face authentication for private repositories
- Results may vary between runs due to model stochasticity

## 🤝 Contributing

Feel free to:
- Add more hate speech detection models
- Improve the evaluation metrics
- Add visualization capabilities
- Enhance documentation

## 📄 License

This project uses pre-trained models from Hugging Face. Please refer to individual model licenses:
- [Facebook RoBERTa](https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target)
- [Cardiff NLP Models](https://huggingface.co/cardiffnlp)
- [KoalaAI](https://huggingface.co/KoalaAI/HateSpeechDetector)
- [Toxigen](https://huggingface.co/tomh/toxigen_roberta)

## 🙏 Acknowledgments

- Hugging Face for providing the Transformers library and model hub
- All model creators and contributors
- The open-source community for making these models publicly available



