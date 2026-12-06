# English to Tamil Neural Machine Translation

A beginner-friendly mini project demonstrating an **encoder-decoder** model with GRUs. It includes a Flask app, a small English–Tamil parallel dataset, and a responsive browser interface.

> **Learning demo:** The included dataset has only 20 pairs. The model learns from scratch and handles only a few familiar patterns. It is not a general-purpose or production translation system.

## Files

- `model.py` — tokenizer, vocabularies, GRU encoder-decoder, training, and greedy decoding.
- `train.py` — trains the model and saves its checkpoint.
- `app.py` — Flask frontend and translation API server.
- `data/parallel_sentences.csv` — sample sentence pairs.
- `templates/` and `static/` — frontend files.

## Windows setup

Requires Python 3.10+. Open PowerShell in this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python app.py
```

Visit **http://127.0.0.1:5000**. CPU training may take a few minutes. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python app.py
```

Visit **http://127.0.0.1:5000**. Keep the terminal open while using the app; stop with Ctrl+C.

## Add examples and retrain

Add aligned rows to `data/parallel_sentences.csv`, keeping the `english,tamil` header and UTF-8 encoding. Run `python train.py` to replace the saved model.

## How it works

1. **Tokenization:** Split sentences into word and punctuation tokens, then map tokens to integer IDs.
2. **Encoder:** An embedding layer and GRU read English IDs and produce a final hidden state.
3. **Decoder:** A second GRU starts from that state and predicts Tamil tokens one by one, using its prior token as input.
4. **Training:** Cross-entropy compares predictions with reference translations; Adam updates model weights.
5. **Inference:** Greedy decoding selects the most likely next token until an end marker or length limit.

This starter has no attention, large corpus, subword tokenizer, or pretrained weights. Its word-level vocabulary cannot handle unfamiliar words well. Output quality is for demonstration only. A larger licensed corpus, attention, or a pretrained multilingual transformer could improve it.

## Sample inputs

`hello` · `thank you` · `how are you` · `I love Tamil` · `what is your name`

Output varies and is not guaranteed to be correct.

## Mini project report

**Abstract:** Learn a mapping from English token sequences to Tamil token sequences with a GRU encoder-decoder.

**Objectives:** Understand sequence-to-sequence learning, train on parallel examples, and connect inference to a web interface.

**Architecture:** English tokens → embedding → GRU encoder → hidden state → GRU decoder → Tamil token predictions.

**Tools:** Python, PyTorch, Flask, HTML, CSS, and JavaScript.

**Limitations:** Tiny dataset, word-level vocabulary, no attention, and no pretrained weights.

**Future improvements:** Larger parallel corpus, validation metrics, attention, subword tokenization, and pretrained multilingual translation.
