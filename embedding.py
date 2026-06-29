import re


class SimpleTokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

print("== Loading source text ==")
with open("the_verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("Total number of characters:", len(raw_text))

print("== Creating embeddings ==")
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print("Number of raw tokens: ", len(preprocessed))

all_tokens = sorted(set(preprocessed))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab_size = len(all_tokens)
print("Vocabulary size: ", vocab_size)

vocab = {token:integer for integer,token in enumerate(all_tokens)}

print("== Testing Tokenizer ==")
tokenizer = SimpleTokenizer(vocab)
text = """It's the last he painted, you know, Mrs. Gisburn said with pardonable pride. Hello He said."""
ids = tokenizer.encode(text)
print(ids)

print(tokenizer.decode(ids))
