import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    if max_len is None:
        max_len = 0
        for seq in seqs:
            if len(seq) > max_len: 
                max_len = len(seq)

    out = np.full((len(seqs), max_len), pad_value)

    for idx, seq in enumerate(seqs):
        for jdx, j in enumerate(seq):
            if jdx < max_len:
                out[idx, jdx] = j
    
    return out