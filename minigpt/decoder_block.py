import torch.nn as nn
from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward


class DecoderBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, hidden_dim, dropout=0.1):
        super().__init__()

        self.attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, hidden_dim, dropout)

        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)


    def forward(self, x):
        # Residual + Attention
        attention_output = self.dropout1(self.attention(x))
        x = self.layer_norm1(x + attention_output)

        # Residual + Feed Forward
        ff_output = self.dropout2(self.feed_forward(x))
        x = self.layer_norm2(x + ff_output)

        return x
