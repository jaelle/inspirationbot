"""Load a local/Hub GPT-2 checkpoint once and generate bounded continuations."""
import json
from pathlib import Path
import threading

DEFAULT_GENRES = {'mystery':'Mystery', 'young_adult_literature':'Young adult literature', 'fantasy':'Fantasy', 'crime_fiction':'Crime fiction', 'science_fiction':'Science fiction', 'historical_novel':'Historical novel', 'speculative_fiction':'Speculative fiction', 'childrens_literature':"Children's literature", 'suspense':'Suspense', 'thriller':'Thriller'}


class Generator:
    def __init__(self, checkpoint='openai-community/gpt2', device=None):
        self.checkpoint = str(checkpoint)
        self.device = device
        self.tokenizer = self.model = None
        self.lock = threading.Lock()
        metadata = Path(self.checkpoint)/'inspirationbot.json'
        self.genres = json.loads(metadata.read_text(encoding='utf-8'))['genres'] if metadata.is_file() else {}

    @property
    def description(self):
        return 'Genre-trained local model' if self.genres else 'Base GPT-2 preview — genre control requires a trained checkpoint'

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(self.checkpoint, trust_remote_code=False)
        self.device = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device).eval()
        if self.device == 'cpu':
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        # Recognize existing checkpoints from the original tutorial too.
        if not self.genres:
            vocabulary = self.tokenizer.get_vocab()
            self.genres = {tag: name for tag,name in DEFAULT_GENRES.items() if f'<{tag}_bos>' in vocabulary}
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt, genre=None, max_new_tokens=64, num_sequences=3):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError('Enter a prompt between 1 and 2,000 characters.')
        if not isinstance(max_new_tokens, int) or not 16 <= max_new_tokens <= 256:
            raise ValueError('Choose between 16 and 256 new tokens.')
        if not isinstance(num_sequences, int) or not 1 <= num_sequences <= 3:
            raise ValueError('Choose between 1 and 3 suggestions.')
        import torch
        with self.lock:
            self._load()
            if self.genres and genre not in self.genres:
                raise ValueError('Choose a genre available in this model.')
            text = (f'<{genre}_bos>' if self.genres else '') + prompt.strip()
            inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
            length = inputs['input_ids'].shape[1]
            context = getattr(self.model.config, 'max_position_embeddings', 1024)
            if length + max_new_tokens > context:
                raise ValueError('The prompt is too long for this model. Shorten it or request fewer new tokens.')
            with torch.inference_mode():
                result = self.model.generate(**inputs, do_sample=True, top_k=40, top_p=0.95, max_new_tokens=max_new_tokens, num_return_sequences=num_sequences, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id)
            return [self.tokenizer.decode(row[length:], skip_special_tokens=True).strip() for row in result]
