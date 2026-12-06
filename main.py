import tokenizer
import bigram
import numpy as np

def main(): 

    # Bigram Probability train and val testing
    # with open("data/tiny_shakespeare.txt", encoding="utf-8") as f:
    #     full_text = f.read()

    # with open("data/80%t_s.txt", encoding="utf-8") as f:
    #     train_data = f.read()

    # with open("data/20%t_s.txt", encoding="utf-8") as f:
    #     eval_data = f.read()

    # vocab = tokenizer.vocabulary(full_text)

    # prob_train = bigram.bigram_probability(train_data, vocab.char_to_id)
    # enc_new = tokenizer.encode(eval_data, vocab.char_to_id)
    # enc_trained = tokenizer.encode(train_data, vocab.char_to_id)

    # print(bigram.avg_loss(prob_train, enc_new))
    # print(bigram.avg_loss(prob_train, enc_trained))


    # Softmax Testing
    # logits = bigram.bigram_frequency("abbbb", {"a": 0, "b": 1})
    # print(bigram.softmax_probability(logits))


    # Run bigram
    # bigram.run_bigram("data/tiny_shakespeare.txt", "hellow", 1000)

    # softmax cross verification with original log probability
    # with open("data/tiny_shakespeare.txt", encoding="utf-8") as f:
    #     full_text = f.read()

    # vocab = tokenizer.vocabulary(full_text)

    # count = bigram.bigram_frequency(full_text, vocab.char_to_id)
    # prob = bigram.bigram_probability(count)

    # logits = np.log(count)
    # soft_max_log_prob = bigram.softmax_probability(logits)

    # print(np.allclose(prob, soft_max_log_prob)) 
    
    return 


if __name__ == "__main__":
    main()