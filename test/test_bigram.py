import numpy as np
from pytest import approx
import bigram
import tokenizer

V = {"a": 0, "b": 1}

def test_softmax_matches_probability():
    counts = bigram.bigram_frequency("abbbb", {"a": 0, "b": 1})
    probs = bigram.bigram_probability(counts)
    soft = bigram.softmax_probability(np.log(counts))
    assert np.allclose(probs, soft)

def test_probability_rows_sum_to_one():
    counts = bigram.bigram_frequency("abab", {"a": 0, "b": 1})
    probs = bigram.bigram_probability(counts)
    assert np.allclose(probs.sum(axis=1), 1.0)

def test_frequency_smoothing():
    counts = bigram.bigram_frequency("ab", {"a": 0, "b": 1})
    assert counts[0, 1] == 2
    assert counts[1, 0] == 1

def test_avg_loss_hand_computed():
    probs = bigram.bigram_probability(bigram.bigram_frequency("abab", V))
    assert bigram.avg_loss(probs, [0, 1]) == approx(-np.log(0.75))

def test_avg_loss_uniform_is_log_vocab_size():
    probs = np.full((2, 2), 0.5)
    assert bigram.avg_loss(probs, [0, 1, 0, 0]) == approx(np.log(2))

def test_train_loss_below_unseen_loss():
    probs = bigram.bigram_probability(bigram.bigram_frequency("abababab", V))
    train = bigram.avg_loss(probs, tokenizer.encode("abababab", V))
    other = bigram.avg_loss(probs, tokenizer.encode("bbbbbbbb", V))
    assert train < other

def test_softmax_rows_sum_to_one():
    out = bigram.softmax_probability(np.array([[1.0, 2.0], [0.0, 0.0]]))
    assert out.sum(axis=1) == approx([1.0, 1.0])

def test_softmax_large_logits_no_overflow():
    out = bigram.softmax_probability(np.array([[1000.0, 1001.0]]))
    assert not np.isnan(out).any()
    assert out[0] == approx([0.2689414, 0.7310586])

def test_forward_pass():
    vocab = tokenizer.vocabulary("abbbabablkjdjjfieodfijodm,cznvooisejf")
    rand_logit = bigram.random_logits(vocab.vocab_size)
    softmaxxed = bigram.softmax_probability(rand_logit)
    avg_loss = bigram.avg_loss(softmaxxed, tokenizer.encode("abbbabablkjdjjfieodfijodm,cznvooisejf", vocab.char_to_id))
    assert avg_loss == approx(2.7, abs=0.3)