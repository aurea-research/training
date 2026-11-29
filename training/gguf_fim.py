"""Verify the token vocabulary of a Q4_K_M GGUF export."""

from gguf import GGUFReader, LlamaFileType

from tokenize_fim import CONTROL, verify


def verify_gguf(path, tokenizer):
    verify(tokenizer)
    reader = GGUFReader(str(path))
    dtype = reader.get_field("general.file_type")
    eos = reader.get_field("tokenizer.ggml.eos_token_id")
    tokens = reader.get_field("tokenizer.ggml.tokens")
    if dtype is None or int(dtype.parts[dtype.data[0]][0]) != LlamaFileType.MOSTLY_Q4_K_M:
        raise ValueError("Expected a Q4_K_M GGUF")
    if eos is None or int(eos.parts[eos.data[0]][0]) != tokenizer.eos_token_id:
        raise ValueError("GGUF EOS does not match the reference tokenizer")
    if tokens is None:
        raise ValueError("GGUF tokenizer vocabulary is missing")
    vocab = tokenizer.get_added_vocab()
    for marker in CONTROL:
        if marker not in vocab:
            continue
        token_id = vocab[marker]
        if token_id >= len(tokens.data) or tokens.parts[tokens.data[token_id]].tobytes().decode() != marker:
            raise ValueError("GGUF FIM marker does not match its reference token ID")
