import tokenizer

def test_encode_to_decode():
    data = "abbaba"
    vocab = tokenizer.vocabulary(data)
    encoded = tokenizer.encode(data, vocab.char_to_id)
    assert tokenizer.decode(encoded, vocab.id_to_char) == data