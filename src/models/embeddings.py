"""Text encoders for retrieval.

MedCPT (Jin et al. 2023, Bioinformatics 39(11):btad651): two BERT-base encoders trained contrastively on PubMed search logs, one
for articles and one for queries. Following the model cards (ncbi/MedCPT-Article-Encoder, ncbi/MedCPT-Query-Encoder): an article
is given as a [title, text] pair and cut at 512 tokens, a query is cut at 64 tokens, and a text's embedding is the vector of the
first ([CLS]) token of the last layer (768 numbers). Article and query embeddings are compared by inner product, as in MedCPT's
own retrieval and in the base paper's corpus notebook (a flat inner-product index).

BGE (Xiao et al. 2023, BAAI/bge-large-en-v1.5, 335 million parameters, 1,024 numbers per text; the researcher chose the large size and
dropped E5) is the general-purpose encoder of the retrieval comparison. Following its model card (◻ read from memory: the sandbox
cannot reach Hugging Face): its search instruction goes before a QUESTION only, passages are given as they are, the vector is the
first ([CLS]) vector scaled to length 1 (so the inner product is the cosine), and texts are cut at 512 tokens.

On a GPU the encoders run in half precision (float16) for speed; the precision is recorded with the index. torch and
transformers are imported only when an encoder is built, so the rest of the code (and its tests) does not need them."""
import os

MEDCPT = {"article": "ncbi/MedCPT-Article-Encoder", "query": "ncbi/MedCPT-Query-Encoder", "dim": 768,
          "max_tokens": {"article": 512, "query": 64}}
REVISION = {"article": None, "query": None}      # the model commits, to pin from the first download (None: the latest)


def revision_from_path(path):
    """The model commit from a Hugging Face cache path (.../snapshots/<commit>/config.json); None for any other path."""
    parts = os.path.normpath(path).replace("\\", "/").split("/")
    return parts[-2] if len(parts) >= 3 and parts[-3] == "snapshots" else None


def article_input(chunk):
    """The [title, text] pair MedCPT's article encoder expects; chunks without a title get an empty one."""
    return [chunk.get("title") or "", chunk["text"]]


class MedCPT:
    """One MedCPT encoder ("article" or "query"). encode(items) returns the embeddings of a batch as little-endian float16 bytes,
    one row of 768 numbers per item, in the order given."""
    name, dim = "medcpt", MEDCPT["dim"]

    def __init__(self, kind="article", device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.kind = torch, kind
        self.repo = MEDCPT[kind]
        pin = {"revision": REVISION[kind]} if REVISION[kind] else {}
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo, **pin)
        self.model = AutoModel.from_pretrained(self.repo, **pin).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device)
        self.precision = "float16" if self.device == "cuda" else "float32"
        self.max_tokens = MEDCPT["max_tokens"][kind]
        from huggingface_hub import hf_hub_download
        self.revision = revision_from_path(hf_hub_download(self.repo, "config.json", **pin))
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else None

    def document_input(self, chunk):
        return article_input(chunk)

    def describe(self):
        return {"encoder": self.name, "model": self.repo, "revision": self.revision, "device": self.device, "gpu": self.gpu,
                "precision": self.precision, "max_tokens": self.max_tokens, "dim": self.dim,
                "vector": "[CLS] of the last layer; inner product", "input": "[title, text]" if self.kind == "article" else "the question text"}

    def encode(self, items):
        with self.torch.no_grad():
            batch = self.tokenizer(items, truncation=True, padding=True, return_tensors="pt", max_length=self.max_tokens)
            vectors = self.model(**batch.to(self.device)).last_hidden_state[:, 0, :]
            if not self.torch.isfinite(vectors.to(self.torch.float16)).all():
                raise SystemExit("an embedding has a value that is not a finite float16 number; nothing more was written")
        return vectors.to(self.torch.float16).cpu().numpy().astype("<f2").tobytes()


DENSE = {"bge": {"repo": "BAAI/bge-large-en-v1.5", "pooling": "cls", "dim": 1024,
                 "query_prefix": "Represent this sentence for searching relevant passages: ", "document_prefix": ""}}
DENSE_MAX_TOKENS = 512


def prefixed(name, kind, texts):
    """The texts with the model's own prefix for a "query" or a "document" (a passage)."""
    prefix = DENSE[name]["query_prefix" if kind == "query" else "document_prefix"]
    return [prefix + t for t in texts]


class DenseEncoder:
    """BGE (name "bge") as a "query" or a "document" encoder. encode(items) returns little-endian float16 bytes, one row of
    1,024 numbers per item, scaled to length 1; a passage is the chunk text alone (no title)."""
    def __init__(self, name, kind="document", device=None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
        if name not in DENSE or kind not in ("query", "document"):
            raise SystemExit(f"unknown encoder {name!r} / {kind!r}")
        self.torch, self.name, self.kind, self.cfg = torch, name, kind, DENSE[name]
        self.dim = self.cfg["dim"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["repo"])
        self.model = AutoModel.from_pretrained(self.cfg["repo"]).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device)
        self.precision = "float16" if self.device == "cuda" else "float32"
        self.revision = revision_from_path(hf_hub_download(self.cfg["repo"], "config.json"))
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else None

    def document_input(self, chunk):
        return chunk["text"]

    def describe(self):
        return {"encoder": self.name, "model": self.cfg["repo"], "revision": self.revision, "device": self.device, "gpu": self.gpu,
                "precision": self.precision, "max_tokens": DENSE_MAX_TOKENS, "dim": self.dim,
                "vector": f"{self.cfg['pooling']} pooling, length 1; inner product", "input": "question" if self.kind == "query" else "passage text"}

    def encode(self, items):
        torch = self.torch
        with torch.no_grad():
            batch = self.tokenizer(prefixed(self.name, self.kind, items), truncation=True, padding=True, return_tensors="pt",
                                   max_length=DENSE_MAX_TOKENS).to(self.device)
            hidden = self.model(**batch).last_hidden_state.float()
            if self.cfg["pooling"] == "cls":
                vectors = hidden[:, 0, :]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).float()
                vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
            norms = vectors.norm(dim=-1)
            if not ((norms > 0.99) & (norms < 1.01)).all() or not torch.isfinite(vectors.to(torch.float16)).all():
                raise SystemExit("an embedding is not a finite vector of length 1; nothing more was written")
        return vectors.to(torch.float16).cpu().numpy().astype("<f2").tobytes()
