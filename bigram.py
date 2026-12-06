import numpy as np
import tokenizer

def bigram_frequency(data: str, vocabulary: dict[str, int]) -> np.ndarray:
    # Initialize V x V size matrix with 0
    matrix = np.zeros((len(vocabulary), len(vocabulary))) 

    # Count pair frequency
    for i in range(len(data) - 1): 
        curr_ID = vocabulary[data[i]]
        next_ID = vocabulary[data[i+1]]

        matrix[curr_ID, next_ID] += 1

    #Smooth the matrix to prevent probability of zero
    matrix += 1
    return matrix

def bigram_probability(freq_matrix: np.ndarray) -> np.ndarray:
    # Return the probabilities of based on the frequencies
    return freq_matrix / np.sum(freq_matrix, axis=1, keepdims=True)


def run_bigram(dataset_path: str, seed: str, loops: int) -> None:

    # Get file text as str
    with open(dataset_path, encoding="utf-8") as f:
        text = f.read()

    # Generate vocabulary based on dataset text
    vocabulary = tokenizer.vocabulary(text)
    freq_matrix = bigram_frequency(text, vocabulary[0])

    # Calculate the bigram probability
    probs = bigram_probability(freq_matrix)

    # Tokenize seed
    out = tokenizer.encode(seed, vocabulary[0])
    # The last character in out used to predict the next character
    curr = out[-1]

    for _ in range(loops):
        # Loop and randomluy choose from the probability matrix and add to seed
        curr = np.random.choice(len(probs), p=probs[curr])
        out.append(curr)

    # Output the decoded string
    print(tokenizer.decode(out, vocabulary[1]))
    return

def avg_loss(prob: np.ndarray, encoded: list[int]) -> float:
    total = 0 
    count = 0

    for i in range(len(encoded) - 1):
        curr_ID = encoded[i]
        next_ID = encoded[i+1]
        total += np.log(prob[curr_ID, next_ID]) * -1
        count += 1

    return total / count

def softmax_probability(freq_matrix: np.ndarray) -> np.ndarray:

    # Subtract the largest in the row
    freq_matrix = freq_matrix - np.max(freq_matrix, axis=1, keepdims=True)

    exp_rows = np.exp(freq_matrix)
    total = np.sum(exp_rows, axis=1, keepdims=True)

    return exp_rows / total