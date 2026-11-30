"""Versioned, offline sentence embeddings of all grounded team-state facts.

The local model card specifies attention-mask mean pooling and L2 normalization.
Each fact is encoded separately so shared JSON scaffolding cannot dominate cosine
similarity. Long facts are chunked without dropping a suffix. Phase, verification,
typed values and one-sided gains remain the merge partition's hard constraints.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

PREFIX = 'local-minilm-v1:'
SUMMARY_PREFIX = 'local-minilm-summary-v2:'
ENCODING_RULE = 'fact-mean-camelcase-chunk254-v1'
MODEL_FILES = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
               'special_tokens_map.json', 'vocab.txt', 'sentence_bert_config.json', '1_Pooling/config.json')


def model_manifest(directory):
    directory = Path(directory)
    rows = {}
    for name in MODEL_FILES:
        path = directory / name
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        rows[name] = h.hexdigest()
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(sha256=digest, files=rows, encoding_rule=ENCODING_RULE)


def local_model_id(directory, *, summary=False):
    path = Path(directory).resolve()
    return f'{SUMMARY_PREFIX if summary else PREFIX}{path}#sha256={model_manifest(path)["sha256"]}'


def _phrase(value):
    if isinstance(value, (list, tuple)):
        return ' / '.join(_phrase(item) for item in value)
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    value = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', value)
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', value).replace('_', ' ')


def fact_text(fact):
    kind, subject, value = fact
    return f'{_phrase(kind)}: {_phrase(subject)}: {_phrase(value)}'


class LocalStateEncoder:
    def __init__(self, identifier):
        prefix = SUMMARY_PREFIX if identifier.startswith(SUMMARY_PREFIX) else PREFIX
        if not identifier.startswith(prefix) or '#sha256=' not in identifier:
            raise ValueError('Local semantic model requires a pinned SHA256 identifier')
        directory, expected = identifier[len(prefix):].rsplit('#sha256=', 1)
        self.directory = Path(directory)
        self.manifest = model_manifest(self.directory)
        if self.manifest['sha256'] != expected:
            raise ValueError('Local semantic model fingerprint mismatch')
        self.encoding_rule = ('joint-grounded-summary-chunk254-v2'
                              if prefix == SUMMARY_PREFIX else ENCODING_RULE)
        self.manifest['encoding_rule'] = self.encoding_rule
        settings = json.loads((self.directory / 'sentence_bert_config.json').read_text())
        pool = json.loads((self.directory / '1_Pooling/config.json').read_text())
        if settings['max_seq_length'] != 256 or not pool['pooling_mode_mean_tokens']:
            raise ValueError('Unsupported local semantic pooling configuration')
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.directory, local_files_only=True).to('cpu').float().eval()
        if self.model.config.model_type != 'bert' or self.model.config.hidden_size != 384:
            raise ValueError('Unsupported local semantic encoder architecture')
        self.fact_vectors = {}
        self.state_vectors = {}
        self.token_lengths = {}
        self.chunk_counts = {}

    def encode_summaries(self, summaries):
        """Encode the joint accumulated state summary, not mean fact vectors."""
        self._encode_facts(summaries)
        return [self.fact_vectors[text] for text in summaries]

    def _encode_facts(self, texts):
        missing = sorted(set(texts) - self.fact_vectors.keys())
        chunks, owners, lengths = [], [], []
        for text in missing:
            ids = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)['input_ids']
            self.token_lengths[text] = len(ids)
            pieces = [ids[i:i+254] for i in range(0, len(ids), 254)] or [[]]
            self.chunk_counts[text] = len(pieces)
            for piece in pieces:
                tokens = [self.tokenizer.cls_token_id, *piece, self.tokenizer.sep_token_id]
                chunks.append(dict(input_ids=tokens, attention_mask=[1] * len(tokens)))
                owners.append(text)
                lengths.append(max(1, len(piece)))
        totals = {}
        torch = self.torch
        with torch.inference_mode():
            for start in range(0, len(chunks), 32):
                batch = self.tokenizer.pad(chunks[start:start+32], padding=True, return_tensors='pt')
                output = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1)
                vectors = torch.nn.functional.normalize((output * mask).sum(1) / mask.sum(1).clamp(min=1), dim=1)
                for text, length, vector in zip(owners[start:start+32], lengths[start:start+32], vectors, strict=True):
                    totals[text] = totals.get(text, torch.zeros_like(vector)) + vector * length
        for text, vector in totals.items():
            self.fact_vectors[text] = torch.nn.functional.normalize(vector, dim=0).tolist()

    def encode(self, bodies, conclusion_weight=2.0):
        parsed = [json.loads(body) if isinstance(body, str) else body for body in bodies]
        rows = []
        for state in parsed:
            facts = [(fact_text(f), conclusion_weight if f[0] == 'conclusion' else 1.0) for f in state['facts']]
            rows.append(facts or [('No task progress facts have been observed.', 1.0)])
        self._encode_facts(text for row in rows for text, _ in row)
        result = []
        torch = self.torch
        for state, facts in zip(parsed, rows, strict=True):
            key = json.dumps([ENCODING_RULE, conclusion_weight, state], sort_keys=True, ensure_ascii=False)
            if key not in self.state_vectors:
                vector = sum((torch.tensor(self.fact_vectors[text]) * weight for text, weight in facts),
                             torch.zeros(384))
                if not torch.isfinite(vector).all() or vector.norm() == 0:
                    raise ValueError('Invalid local semantic state vector')
                self.state_vectors[key] = torch.nn.functional.normalize(vector, dim=0).tolist()
            result.append(self.state_vectors[key])
        return result

    def statistics(self):
        return dict(unique_fact_texts=len(self.fact_vectors), state_vectors=len(self.state_vectors),
                    encoded_chunks=sum(self.chunk_counts.values()),
                    multi_chunk_facts=sum(n > 1 for n in self.chunk_counts.values()),
                    maximum_fact_tokens=max(self.token_lengths.values(), default=0), dropped_tokens=0,
                    dimension=384, device='cpu', dtype='float32',
                    encoding_rule=getattr(self, 'encoding_rule', ENCODING_RULE))


@lru_cache(maxsize=2)
def get_encoder(identifier):
    return LocalStateEncoder(identifier)
