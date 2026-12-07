# Shakespeare Text Generator — Character-Level LSTM

Recurrent neural network (LSTM) trained from scratch with PyTorch to generate text in the style of Shakespeare's plays, one character at a time.

## How it works
- **Data:** Shakespeare's plays as plain text, split into training and validation sets.
- **Vocabulary:** 65 unique characters (letters, punctuation, spaces and line breaks).
- **Model:** embedding → LSTM → linear layer that scores the next character.
- **Training:** cross-entropy loss, 15 epochs; the best model is the one with the lowest validation loss.
- **Generation:** starting from a seed (e.g. `ROMEO:`), the model samples the next character from the softmax probabilities and feeds it back with its hidden state. **Temperature** controls how risky the sampling is.

## Results
| Metric | Untrained | Trained |
|---|---|---|
| Validation loss | 4.181 | 1.506 |
| Perplexity (validation) | 65.42 | **4.51** |
| Next-character accuracy | 1.9 % | **55.4 %** |

Final training loss: 1.256 → slight overfitting, but validation loss never increased.

### Generated text quality (3,000 characters each)
| Source | Real words | Copied lines | Avg. line length |
|---|---|---|---|
| Real Shakespeare (validation) | 97.8 % | 0.0 % | 32.5 |
| Untrained network | 6.6 % | 0.0 % | 95.9 |
| Trained, temperature 0.5 | 98.8 % | 0.0 % | 33.3 |
| Trained, temperature 0.8 | 95.6 % | 0.0 % | 32.5 |
| Trained, temperature 1.2 | 79.5 % | 0.0 % | 34.7 |

- **0 % copied lines:** the model writes new text instead of memorizing the training set.
- **Temperature:** 0.5 is safe but repetitive, 0.8 is a good balance, and 1.2 starts inventing words.

![Learning curves](docs/learning_curves.png)

## Sample (temperature 0.8)
```
ROMEO:
It is a father's name to the duke;
For your consuls with gold for lapity.

MISTRESS OVERDONE:
Well, come; so devil that conceit is thy
brothers; where you are prompt to her love.
```
More samples in [`samples/generated_poems.md`](samples/generated_poems.md).

## Limitations
The model learns spelling, play format (character names, line breaks) and Shakespearean vocabulary, but not meaning. A larger model (e.g. a Transformer) and more data would be needed for coherent text.

## How to run
Open the notebook in Google Colab → Runtime → Change runtime type → **T4 GPU** → Run all.

## Team
Academic project — Artificial Intelligence, Universidad de Envigado (team of 4).

## Tech stack
Python · PyTorch · LSTM · NLP · Google Colab