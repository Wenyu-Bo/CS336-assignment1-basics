import pickle
import regex as re
from collections.abc import Iterable, Iterator

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []

        existing_tokens = set(self.vocab.values())
        for token in self.special_tokens:
            if token.encode('utf-8') not in existing_tokens:
                new_id = max(self.vocab, default= -1) + 1
                self.vocab[new_id] = token.encode('utf-8')
                existing_tokens.add(token.encode('utf-8'))
        
        self.token_to_id = {
            token: idx for idx, token in self.vocab.items()
        }

        self.merges_order = {
            pair: order for order, pair in enumerate(self.merges)
        }


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as vocab_f:
            vocab = pickle.load(vocab_f)
        with open(merges_filepath, "rb") as merges_f:
            merges = pickle.load(merges_f)
        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:
        pattern = "(" + "|".join(
            re.escape(t) 
            for t in sorted(self.special_tokens, key = len, reverse = True)
            ) + ")"

        chunks = re.split(pattern, text) if self.special_tokens else [text]

        res = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        for chunk in chunks:
            if chunk in self.special_tokens:
                res.append(self.token_to_id[chunk.encode('utf-8')])
            elif chunk == '':
                continue
            else:
                for word in re.finditer(PAT, chunk):
                    pre_token = word.group()
                    seq = tuple(bytes([b]) for b in pre_token.encode('utf-8'))
                    need_merge_pairs = set([pair for pair in zip(seq, seq[1:]) if pair in self.merges_order])

                    while len(need_merge_pairs) > 0:
                        merging_pair = min(need_merge_pairs, key = lambda pair: self.merges_order[pair])
                        new_seq = []
                        i = 0
                        while i < len(seq):
                            if i+1 < len(seq) and (seq[i], seq[i+1]) == merging_pair:
                                new_seq.append(merging_pair[0] + merging_pair[1])
                                i+=2
                            else:
                                new_seq.append(seq[i])
                                i+=1
                        seq = tuple(new_seq)
                        need_merge_pairs = set([pair for pair in zip(seq, seq[1:]) if pair in self.merges_order])

                    for token in seq:
                        res.append(self.token_to_id[token])

        return res


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)
    
    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode(errors='replace')

        