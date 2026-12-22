# 06 - Deep Learning Core

From MLP + backprop to Transformers and generative models.

## Planned notebooks

- `01_mlp_backprop.ipynb` - MLP from scratch, backpropagation intuition
- `02_activations_regularization_norm.ipynb` - activations, dropout, weight decay, BatchNorm vs LayerNorm
- `03_cnn_basics.ipynb` - convolution, pooling, receptive fields
- `04_rnn_lstm_gru.ipynb` - sequence models concept + minimal implementation
- `05_transformer_self_attention.ipynb` - Q/K/V, positional encoding, encoder/decoder
- `06_transfer_learning.ipynb` - linear probe vs fine-tuning vs LP-FT, LLRD/warmup, BatchNorm pitfalls, forgetting (L2-SP, EWC), domain shift (importance weighting, AdaBN, DANN/MMD), distillation; ResNet-18 → CIFAR-10, Lightning `BackboneFinetuning`, Keras/timm/HF equivalents