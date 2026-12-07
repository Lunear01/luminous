import numpy as np
import tokenizer

def random_logits(vocab_size: int) -> np.ndarray:
    return np.random.rand(vocab_size, vocab_size)

def bigram_frequency(data: str, char_to_id: dict[str, int]) -> np.ndarray:
    # Initialize V x V size matrix with 0
    counts = np.zeros((len(char_to_id), len(char_to_id)))

    # Count pair frequency
    for i in range(len(data) - 1):
        curr_id = char_to_id[data[i]]
        next_id = char_to_id[data[i+1]]

        counts[curr_id, next_id] += 1

    #Smooth the matrix to prevent probability of zero
    counts += 1
    return counts

def bigram_probability(counts: np.ndarray) -> np.ndarray:
    # Return the probabilities of based on the frequencies
    return counts / np.sum(counts, axis=1, keepdims=True)


def run_bigram(dataset_path: str, seed: str, num_chars: int) -> None:

    # Get file text as str
    with open(dataset_path, encoding="utf-8") as f:
        text = f.read()

    # Generate vocabulary based on dataset text
    vocab = tokenizer.vocabulary(text)

    char_to_id, id_to_char = vocab.char_to_id, vocab.id_to_char
    counts = bigram_frequency(text, char_to_id)

    # Calculate the bigram probability
    probs = bigram_probability(counts)

    # Tokenize seed
    token_ids = tokenizer.encode(seed, char_to_id)
    # The last character in token_ids used to predict the next character
    curr_id = token_ids[-1]

    for _ in range(num_chars):
        # Loop and randomluy choose from the probability matrix and add to seed
        curr_id = np.random.choice(len(probs), p=probs[curr_id])
        token_ids.append(curr_id)

    # Output the decoded string
    print(tokenizer.decode(token_ids, id_to_char))
    return

def avg_loss(probs: np.ndarray, token_ids: list[int]) -> float:
    total_loss = 0
    num_pairs = 0

    for i in range(len(token_ids) - 1):
        curr_id = token_ids[i]
        next_id = token_ids[i+1]
        total_loss += np.log(probs[curr_id, next_id]) * -1
        num_pairs += 1

    return total_loss / num_pairs

def softmax_probability(logits: np.ndarray) -> np.ndarray:

    # Subtract the largest in the row make it more stable
    shifted = logits - np.max(logits, axis=1, keepdims=True)

    exp_logits = np.exp(shifted)
    row_sums = np.sum(exp_logits, axis=1, keepdims=True)

    return exp_logits / row_sums
