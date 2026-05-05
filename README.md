# RNN/LSTM Toy Dataset, custom LSTM cell and Flicker Noise Experiment

This notebook is a small experimental project about recurrent neural networks, sequence memory, and statistical behavior inside an LSTM cell.

The main idea is to make the internal state of the recurrent cell visible enough to measure physical and statistical properties, such as activation fluctuations and spectral behavior. For this purpose, a custom LSTM cell was created and placed into a PyTorch training pipeline.

The project combines two ideas:

1. A simple synthetic sequence dataset inspired by the educational repository [`nicklashansen/rnn_lstm_from_scratch`](https://github.com/nicklashansen/rnn_lstm_from_scratch/tree/master).
2. A flicker noise, or `1/f` noise, analysis inspired by the paper:

   Nicholas Chong Jia Le and Ling Feng, *Self-Organization Towards 1/f Noise in Deep Neural Networks*.

In that paper, the authors study `1/f` noise in deep neural networks by measuring neuron activations. This notebook follows the same general idea on a much smaller synthetic example: train an LSTM on simple symbolic sequences, then inspect internal gate dynamics as time series. The experiment checks whether similar spectral behavior can appear even in this very simple setting.

## Dataset Idea

The dataset is artificial and intentionally simple. It contains short symbolic sequences with repeated or alternating patterns, for example:

- `a a ... b b ... EOS`
- `c c ... d d ... EOS`
- `w w ... q q ... EOS`
- `a b a b ... EOS`
- `w q w q ... EOS`

The prediction task is next-token prediction. Given the current part of a sequence, the network learns to predict the following token.

This kind of dataset is useful because it forces the recurrent model to remember simple temporal structure. For example, after seeing several `a` tokens, the model should learn when `b` tokens and then `EOS` are likely to appear.

## Physical Interpretation

The experiment treats internal neural activations as signals. Instead of focusing only on prediction accuracy, it asks what kind of temporal structure appears inside the trained recurrent cell.

From this point of view, the LSTM is not only a machine learning model but also a dynamical system. The forget gate produces a fluctuating signal over time, and this signal can be studied with tools normally used in statistical physics or signal analysis.

The flicker noise part of the notebook is therefore an attempt to look for scale-free behavior in the internal dynamics of the trained model.

## Requirements

The notebook uses:

- Python 3
- NumPy
- PyTorch
- Matplotlib
- Jupyter Notebook or Google Colab

Install the basic dependencies with:

```bash
pip install numpy torch matplotlib jupyter
```

## Running the Notebook

Open the notebook with:

```bash
jupyter notebook RNN_LSTM.ipynb
```

Then run the cells from top to bottom.

The current notebook assumes CUDA:

```python
device = torch.device('cuda')
```

If a GPU is not available, change it to:

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

## References

- Nicklas Hansen, Peter E. Christensen, and Alexander R. Johansen, [`rnn_lstm_from_scratch`](https://github.com/nicklashansen/rnn_lstm_from_scratch/tree/master).
- Nicholas Chong Jia Le and Ling Feng, [Self-Organization Towards `1/f` Noise in Deep Neural Networks](https://arxiv.org/abs/2301.08530), arXiv:2301.08530.
