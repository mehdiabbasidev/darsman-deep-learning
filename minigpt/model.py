import torch.nn as nn
from positional_encoding import PositionalEncoding
from decoder_block import DecoderBlock


class MiniGPT(nn.Module):
    def __init__(
            self,vocab_size,embedding_dim,
            num_heads,hidden_dim,num_layers,
            dropout,max_position_length):
        
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.position_encoding = PositionalEncoding(
            embedding_dim,
            max_length=max_position_length,
        )
        
        self.embedding_dropout = nn.Dropout(dropout)

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderBlock(embedding_dim, num_heads, hidden_dim, dropout)
                for _ in range(num_layers)
            ]
        )

        self.output_layer = nn.Linear(embedding_dim, vocab_size)


    def forward(self, x):
        # Token Embedding
        x = self.embedding(x)

        # Positional Encoding
        x = self.position_encoding(x)
        x = self.embedding_dropout(x)

        # Decoder Blocks
        for block in self.decoder_blocks:
            x = block(x)

        # Predict next token
        logits = self.output_layer(x)

        return logits
