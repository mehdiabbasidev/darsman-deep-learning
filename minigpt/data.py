TEXT = """
the animal didn't cross the street because it was tired
the animal crossed the street
the animal was tired
the animal walked slowly along the quiet road
the animal stopped near a large green tree
the street was empty and the weather was cold
the animal wanted to find some food and water
it looked around but it didn't see anything
after a short rest the animal continued walking
it crossed the street and entered a small forest
the forest was dark but the animal was not afraid
it followed a narrow path between the trees
after a while it found a clear stream
the animal drank some water from the stream
then it rested under a tree and watched the birds
the sun began to set behind the mountains
the tired animal decided to return home
it walked back through the forest before it became dark
when the animal reached home it ate some food
finally the animal fell asleep after a long day
"""
SAMPLE_SENTENCE = "the animal didn't cross the street because it was tired"

# ---------------------------------------------------------------------------------
def build_vocab():
    tokens = TEXT.lower().split()
    vocab = sorted(set(tokens))
    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return tokens, vocab, token_to_id, id_to_token

# ---------------------------------------------------------------------------------
def encode_tokens(tokens, token_to_id):
    return [token_to_id[token] for token in tokens]

# ---------------------------------------------------------------------------------
def encode_sentence(sentence, token_to_id):
    tokens = [token.strip(".,!?") for token in sentence.lower().split()]

    try:
        return [token_to_id[token] for token in tokens]
    except KeyError as error:
        raise ValueError(
            f"Word {error} is not in the vocabulary built from TEXT."
        ) from error

# ---------------------------------------------------------------------------------
def load_data():
    tokens, vocab, token_to_id, id_to_token = build_vocab()
    token_ids = encode_tokens(tokens, token_to_id)
    return {
        "vocab_size": len(vocab),
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
        "token_ids": token_ids,
    }

