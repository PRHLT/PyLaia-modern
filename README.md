# PyLaia for Handwritten Text Recognition

This fork of [PyLaia](https://github.com/jpuigcerver/PyLaia) is a PyTorch
toolkit for training and running handwritten text recognition (HTR) models
on text-line images. It was created for the OKAR project’s V5 recognizer,
which uses a ResNet visual encoder.

## Installation

From the repository root, install the toolkit in a Python environment:

```bash
python -m pip install -e .
```

The requirements select `nnutils-pytorch-cuda` by default. For a CPU-only
installation, replace that dependency with `nnutils-pytorch` in
`requirements.txt` before installing. Set `trainer.gpus: 0` in the training,
decoding, and export configurations to run those commands on the CPU.

## Model and training options

The visual encoder and sequence context model can be configured independently
under `crnn` in the model configuration.

| Component | Options |
| --- | --- |
| Visual encoder | `cnn_backend: vgg` selects the original VGG-style convolutional stack. `cnn_backend: resnet` selects a ResNet with configurable depth, initialization weights, and pooling. |
| Sequence context | `context_backend: rnn` selects the recurrent backend, which defaults to bidirectional LSTMs. `context_backend: transformer` selects Transformer layers with configurable depth, model size, attention heads, and dropout. |

Both context backends produce a sequence of CTC scores. The supplied
[model configuration](YAML/pylaia_model.yaml) selects ResNet-34 and LSTM
context modeling.

The fork also adds the following HTR options:

- **Hard negative mining** can repeat training lines with high loss in the
  next epoch. Enable it with `train.hard_negative_mining` and select either
  the highest-loss fraction (`ratio`) or lines whose loss exceeds the epoch
  mean by one standard deviation (`stddev`).
- **Learning rate scheduling** includes linear scheduling and cosine
  annealing with warm restarts alongside reduction on a validation plateau.
  Select `linear`, `cosine_warm_restarts`, or `reduce_on_plateau` with
  `scheduler.name` and enable it with `scheduler.active`.
- **AdamW** is available through `optimizer.name`.
- **N-best CTC decoding** can return ranked alternatives with
  `decode.decoder: nbest` and `decode.nbest`. Greedy decoding remains the default.
- **Logit temperature** can be configured with `output_temperature` under
  `train`, `decode`, or `netout` to scale the logits before the corresponding
  operation.

## Train and recognize text lines

Provide cropped text-line images, training and validation transcript tables,
and a symbol table. Each transcript row contains the image ID followed by
space-separated symbols. The symbol table maps symbols to integer IDs.
Reserve ID 0 for the CTC blank, and use the same word-delimiter token in the
transcripts, symbol table, and configurations. For inference, provide a list
with one image ID or path per line.

Use the files in [YAML/](YAML/) as configuration templates. Set the image,
transcript, symbol table, and inference list paths for your data. Keep
`common.train_path` and `common.model_filename` consistent across commands.
For decoding and score export, set `img_list` and select a trained checkpoint
if you want to override the default selection.

| Command | Purpose |
| --- | --- |
| `pylaia-htr-create-model --config YAML/pylaia_model.yaml` | Create and save a model definition for the symbol table. |
| `pylaia-htr-train-ctc --config YAML/pylaia_train.yaml` | Train the model with CTC on paired line images and transcripts. |
| `pylaia-htr-decode-ctc --config YAML/pylaia_decode.yaml` | Recognize text lines with a trained model. The decoder can also report character or word boundaries. |
| `pylaia-htr-netout --config YAML/pylaia_netout.yaml` | Export CTC scores for external decoding. Set `netout.matrix` for matrix output. |

Run any command with `--help` for its arguments and settings. The
[upstream PyLaia wiki](https://github.com/jpuigcerver/PyLaia/wiki) covers the
standard workflow in more detail.

## Acknowledgments and license

PyLaia was originally developed by Joan Puigcerver and Carlos Mocholí, building
on Joan Puigcerver’s 2017 work on convolutional and recurrent HTR models.
See the [original PyLaia project](https://github.com/jpuigcerver/PyLaia)
for citation details. This fork is distributed under the [MIT License](LICENSE).
