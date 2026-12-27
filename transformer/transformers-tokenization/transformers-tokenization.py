class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        self.word_to_id[self.pad_token] = 0
        self.word_to_id[self.unk_token] = 1
        self.word_to_id[self.bos_token] = 2
        self.word_to_id[self.eos_token] = 3

        self.id_to_word[0] = self.pad_token
        self.id_to_word[1] = self.unk_token
        self.id_to_word[2] = self.bos_token
        self.id_to_word[3] = self.eos_token

        words = set()
        for text in texts:
            words.update(text.lower().split())

        i = 4
        for word in sorted(words):
            self.word_to_id[word] = i
            self.id_to_word[i] = word 
            i += 1

        self.vocab_size = i
    
    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        words = text.lower().split()
        ids = []
        for word in words: 
            id = self.word_to_id.get(word, self.word_to_id[self.unk_token])
            ids.append(id)

        return ids
            

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        words = []
        for id in ids:
            words.append(self.id_to_word.get(id, self.unk_token))

        return " ".join(words)