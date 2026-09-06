import torch
import torch.nn as nn


def train(model, input_data, target_data, vocab_size, epochs=200, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(input_data)
        loss = criterion(
            logits.view(-1, vocab_size),
            target_data.view(-1),
        )
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")


