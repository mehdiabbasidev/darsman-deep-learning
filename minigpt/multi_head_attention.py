import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, dropout=0.1):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        batch_size, seq_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        attention_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        mask = torch.triu(
            torch.ones(seq_length, seq_length),
            diagonal=1,
        ).bool()
        attention_scores = attention_scores.masked_fill(mask, float("-inf"))


        attention_weights = F.softmax(attention_scores, dim=-1)

        attention_weights = self.dropout(attention_weights)

        output = attention_weights @ V

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, embedding_dim)

        return self.output(output)
