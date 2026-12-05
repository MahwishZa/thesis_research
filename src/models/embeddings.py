"""Text encoders for retrieval.

MedCPT (Jin et al. 2023, Bioinformatics 39(11):btad651): two BERT-base encoders trained contrastively on PubMed search logs, one
for articles and one for queries. Following the model cards (ncbi/MedCPT-Article-Encoder, ncbi/MedCPT-Query-Encoder): an article
is given as a [title, text] pair and cut at 512 tokens, a query is cut at 64 tokens, and a text's embedding is the vector of the
first ([CLS]) token of the last layer (768 numbers). Article and query embeddings are compared by inner product, as in MedCPT's
own retrieval and in the base paper's corpus notebook (a flat inner-product index).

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
