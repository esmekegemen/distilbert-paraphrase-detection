# DistilBERT for paraphrase detection

[Interactive portfolio](https://esmekegemen.github.io/ai-portfolio/) · [All experiments](https://github.com/esmekegemen/ai-portfolio)

[Open the selected CLS model on Hugging Face](https://huggingface.co/Egemen27/distilbert-mrpc-cls) · [Validation runs](validation.csv) · [Final test scores](test.csv)

How much of a sentence pair does a classifier need to see? On the Microsoft Research Paraphrase Corpus, a 32-token limit cut short 94.71% of training pairs. Increasing it to 128 preserved every training pair. With the other settings fixed, CLS validation accuracy rose from **72.55% to 85.05%**. The analogous change for mean pooling was 72.55% to 81.86%.

## Design

I compared DistilBERT’s first-token classifier with a masked mean of the final content-token states across both sentences. The mean excludes padding, CLS and both SEP positions. Both heads use a linear transformation, ReLU, dropout and a two-class output. The dataset contains 3,668 training, 408 validation and 1,725 test pairs.

The 16 runs varied one factor at a time around the reference setting. Seven settings were shared across heads and two extra runs varied CLS head dropout. I selected each head by final validation accuracy before testing. The results below come from my experiment report, with seed 42.

| Selected configuration | Validation accuracy | Test accuracy | Paraphrase F1 | Correct |
|---|---:|---:|---:|---:|
| CLS, 3 epochs, no head dropout | 85.54% | 81.62% | 86.41% | 1,408 |
| Masked mean, 5 epochs, 0.1 dropout | 84.56% | 81.45% | 86.50% | 1,405 |

Both selected runs used a learning rate of 2e-5 and a 128-token cap. CLS classified three more pairs correctly. Mean pooling scored 0.09 percentage points higher on positive-class F1. With one seed and different training settings, these results give little reason to prefer one pooling method in general.

## Try the published CLS checkpoint

In a Python environment with PyTorch and Transformers installed, try this new inference example. The first call downloads the checkpoint. The mean-pooling model is not part of that checkpoint.

```python
from transformers import pipeline

classify = pipeline("text-classification", model="Egemen27/distilbert-mrpc-cls")
for second in ["The visitors won the game.", "The visitors lost the game."]:
    pair = {"text": "The visiting team won.", "text_pair": second}
    print(second, classify(pair, truncation=True, max_length=128))
```

One original sanity check confused “won” and “lost” despite their opposite meanings. Try changing only the verb above to see whether high word overlap affects the prediction. A single example cannot establish a general error rate.

[Training notebook](finetune.ipynb) · Run with PyTorch, transformers (4.48 to below 5), datasets, accelerate, scikit-learn, matplotlib and pandas in Jupyter. This adaptation uses local checkpoints and omits Drive mounting and Hub upload. It contains no saved cell outputs.
