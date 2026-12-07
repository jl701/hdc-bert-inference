"""Load the local Rust tokenizer directly, without model or Hub imports."""
from pathlib import Path
import threading


class LocalTokenizer:
    def __init__(self, directory, max_length=128):
        from tokenizers import Tokenizer
        path = Path(directory).resolve() / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError("A local tokenizer.json is required; downloads are disabled")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.no_padding()
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")
        if self.pad_token_id is None:
            raise ValueError("Tokenizer lacks the BERT PAD token")
        self.lock = threading.Lock()

    def encode(self, texts):
        with self.lock:
            encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        return [x.ids for x in encoded], [x.attention_mask for x in encoded]
