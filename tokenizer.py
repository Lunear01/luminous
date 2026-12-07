from typing import NamedTuple

class Vocabulary(NamedTuple):
    char_to_id: dict[str, int]
    id_to_char: dict[int, str]
    vocab_size: int

def vocabulary(data: str) -> Vocabulary:
    """
    Generate a vocabulary based on dataset.

    Returns a tuple of dictionaries
    Index 0: Character to token
    Index 1: Token to character
    """

    result = set()

    for c in data:
        result.add(c)

    # Sort characters in order
    result = sorted (list(result))

    # Builds the vocabulary with input: unique token
    char_to_id = {}
    for i in range (len(result)):
        char_to_id[result[i]] = i

    # Builds the vocab with unique token: input

    id_to_char = {} 

    for i in range (len(result)):
        id_to_char[i] = result[i]

    return Vocabulary(char_to_id, id_to_char, vocab_size=len(char_to_id))

def encode (data: str, data_to_token: dict[str, int]) -> list[int]:
    tokens = [data_to_token[c] for c in data]
    return tokens 

def decode(token: list[int], token_to_data: dict[int, str]) -> str:
    return "".join(token_to_data[i] for i in token)
