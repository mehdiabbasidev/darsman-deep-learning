import torch


def generate_text(model, start_tokens, max_new_tokens=10):
    model.eval()
    tokens = start_tokens.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            output = model(tokens)

            # Take the last token's prediction
            logits = output[:, -1, :]

            # Pick the token with the highest logit
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

            # Append the new token
            tokens = torch.cat([tokens, next_token], dim=1)

    return tokens
