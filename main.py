import tokenizer
import bigram
import numpy as np

def main(): 
    with open("data/tiny_shakespeare.txt", encoding="utf-8") as f:
        full_text = f.read()

    with open("data/80%t_s.txt", encoding="utf-8") as f:
        train_data = f.read()

    with open("data/20%t_s.txt", encoding="utf-8") as f:
        eval_data = f.read()

    vocab = tokenizer.vocabulary(full_text)

    prob_train = bigram.bigram_probability(train_data, vocab[0])
    enc_new = tokenizer.encode(eval_data, vocab[0])
    enc_trained = tokenizer.encode(train_data, vocab[0])

    print(bigram.avg_loss(prob_train, enc_new))
    print(bigram.avg_loss(prob_train, enc_trained))

if __name__ == "__main__":
    main()