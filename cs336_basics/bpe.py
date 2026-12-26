import regex as re
from collections import defaultdict, Counter
import os
from typing import BinaryIO
from multiprocessing import Pool


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def pre_tokenize(input_path, special_tokens, start = 0, end = None):
    with open(input_path, "rb") as f:
        f.seek(start)
        if end is None:
            text = f.read().decode("utf-8")
        else:
            text = f.read(end - start).decode("utf-8")

    pattern = "|".join(re.escape(t) for t in special_tokens)
    chunks = re.split(pattern, text) if special_tokens else [text]

    local_count = Counter()

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    
    for chunk in chunks:
        for word in re.finditer(PAT, chunk):
            local_count[word.group()] += 1

    return local_count


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int = 1
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode('utf-8')

    merges = list()
    num_merges = vocab_size - len(vocab)


    # read file
    if num_processes == 1:
        pre_token_count = pre_tokenize(input_path, special_tokens)
    else:
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(
                f, 120, b"<|endoftext|>"
            )
        args = [
            (input_path, special_tokens, start, end)
            for start, end in zip(boundaries, boundaries[1:])
        ]
        with Pool(num_processes) as pool:
            results = pool.starmap(pre_tokenize, args)
        pre_token_count = Counter()

        for local_count in results:
            pre_token_count.update(local_count)

    # {(b'h', b'e', b'l', b'l', b'o'): 1, 
    # (b' ', b'w', b'o', b'r', b'l', b'd'): 1}
    seq_count = {
        tuple(bytes([b]) for b in pre_token.encode('utf-8')): count
        for pre_token, count in pre_token_count.items()
    }

    # {(b'h', b'e'): 1,
    #  (b'e', b'l'): 1,
    #  (b'l', b'l'): 1,
    #  (b'l', b'o'): 1,
    #  (b' ', b'w'): 1,
    #  (b'w', b'o'): 1,
    #  (b'o', b'r'): 1,
    #  (b'r', b'l'): 1,
    #  (b'l', b'd'): 1}
    pair_count = defaultdict(int)
    pair_to_seq = defaultdict(set)
    for seq, count in seq_count.items():
        for pair in zip(seq, seq[1:]):
            pair_count[pair] += count
            pair_to_seq[pair].add(seq)

    def merge_best(seq, best_pair):
        new_seq = []
        i = 0
        while i < len(seq):
            if i+1 < len(seq) and (seq[i], seq[i+1]) == best_pair:
                new_seq.append(best_pair[0] + best_pair[1])
                i+=2
            else:
                new_seq.append(seq[i])
                i+=1
        return tuple(new_seq)

    for _ in range(num_merges):
        if not pair_count: break

        # (b'w', b'o')
        best_pair = max(
            pair_count,
            key = lambda pair: (pair_count[pair], pair)
        )
        new_token = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[len(vocab)] = new_token

        changing_seqs = list(pair_to_seq[best_pair])

        for seq in changing_seqs:
            # minus count from changing seq
            for pair in zip(seq, seq[1:]):
                pair_count[pair] -= seq_count[seq]
                pair_to_seq[pair].discard(seq)
            
                if pair_count[pair] == 0:
                    del pair_count[pair]
                    del pair_to_seq[pair]
            # merging seq
            new_seq = merge_best(seq, best_pair)
            seq_count[new_seq] = seq_count[seq]
            del seq_count[seq]
            # add counts
            for pair in zip(new_seq, new_seq[1:]):
                pair_count[pair] += seq_count[new_seq]
                pair_to_seq[pair].add(new_seq)

    return vocab, merges