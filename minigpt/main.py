import torch
from data import load_data, encode_sentence, SAMPLE_SENTENCE
from model import MiniGPT
from train import train
from generate import generate_text

# ---------------------------------------------------------------------------------
embedding_dim = 32
num_heads = 4
hidden_dim = 128
num_layers = 2
max_position_length = 512

# ---------------------------------------------------------------------------------
def main():
    dataset = load_data()
    vocab_size = dataset["vocab_size"]
    token_to_id = dataset["token_to_id"]
    id_to_token = dataset["id_to_token"]
    token_ids = dataset["token_ids"]

    input_data  = torch.tensor([token_ids[:-1]])
    target_data = torch.tensor([token_ids[1:]])

    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.1,
        max_position_length=max_position_length,
    )

    train(
        model,
        input_data,
        target_data,
        vocab_size=vocab_size,
        epochs=200,
        lr=0.001,
    )


    sample_ids = encode_sentence(SAMPLE_SENTENCE, token_to_id)
    print(f"sample_ids : \n{sample_ids}\n")

    start = torch.tensor([sample_ids[:3]])
    print(f"start : \n{start}\n")

    greedy_tokens = generate_text(model, start, max_new_tokens=5)
    greedy_text = " ".join(id_to_token[idx.item()] for idx in greedy_tokens[0])
    print("Greedy:  ", greedy_text)

# ---------------------------------------------------------------------------------
if __name__ == "__main__":
    main()



