"""The encoders: MedCPT (article, query, cross-encoder re-ranker) and BGE-small, run locally on the GPU."""

import os


# Text encoders for retrieval.
#
# MedCPT (Jin et al. 2023, Bioinformatics 39(11):btad651): two BERT-base encoders trained contrastively on PubMed search logs, one
# for articles and one for queries. Following the model cards (ncbi/MedCPT-Article-Encoder, ncbi/MedCPT-Query-Encoder): an article
# is given as a [title, text] pair and cut at 512 tokens, and a text's embedding is the vector of the
# first ([CLS]) token of the last layer (768 numbers). Article and query embeddings are compared by inner product, as in MedCPT's
# own retrieval and in the base paper's corpus notebook (a flat inner-product index).
#
# The article encoder (which makes the index) runs in half precision (float16) on a GPU for speed, and its vectors are stored as float16. The query
# encoder runs in float32 and its vectors stay float32, as in the authors' code (dmis-lab/RAG2 has no half precision anywhere): it only encodes a few
# thousand short texts. The cross-encoder runs in float16 on a GPU for speed (its 163,000 passage pairs per search take about 25 minutes on an RTX 2050;
# float32, the authors' choice, is probably 3 to 4 times slower ◻ and was never used); the precision is recorded with the index and with each search.
# torch and transformers are imported only when an encoder is built, so the rest of the code (and its tests) does not need them.

MEDCPT = {"article": "ncbi/MedCPT-Article-Encoder", "query": "ncbi/MedCPT-Query-Encoder", "dim": 768,
          "max_tokens": {"article": 512, "query": 512}}       # the authors' retriever (dmis-lab/RAG2 retriever/query_encode.py, max_length=512) cuts
                                                                    # every query at 512 tokens: a reasoning query is long (the model card's 64 is for short queries)
REVISION = {"article": "d05a736da4bb84ee4057b7f7999485be6ed85465", "query": "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
            "cross": "71caf65d4927987813984f54c284405a13fcca49"}
# the model commits: "article" is the one the committed index was built with (data/processed/index/report.json, a test keeps them equal), so a rebuild
# uses the same weights; "query" and "cross" are the ones her searches were made with (read from Mistral's medcpt.baseline validation search on her
# laptop, 2026-12-14), so every later search uses the same weights


def model_precision(kind, device):
    """The precision a MedCPT model runs in: float32 on a CPU and for the query encoder (cheap); float16 on a GPU for the article encoder (the index
    is float16 anyway) and for the cross-encoder (3 to 4 times faster ◻)."""
    if device != "cuda" or kind == "query":
        return "float32"
    return "float16"


def vector_dtype(kind):
    """The NumPy type of the vectors an encoder returns: float16 for articles (the index), float32 for queries (the authors' queries are float32)."""
    return "<f2" if kind == "article" else "<f4"


def revision_from_path(path):
    """The model commit from a Hugging Face cache path (.../snapshots/<commit>/config.json); None for any other path."""
    parts = os.path.normpath(path).replace("\\", "/").split("/")
    return parts[-2] if len(parts) >= 3 and parts[-3] == "snapshots" else None


def article_input(chunk):
    """The [title, text] pair MedCPT's article encoder expects; chunks without a title get an empty one."""
    return [chunk.get("title") or "", chunk["text"]]


class MedCPT:
    """One MedCPT encoder ("article" or "query"). encode(items) returns the embeddings of a batch as little-endian bytes (`dtype`: float16 for an
    article, float32 for a query), one row of 768 numbers per item, in the order given."""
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
        self.precision = model_precision(kind, self.device)
        if self.precision == "float16":
            self.model.half()
        self.model.to(self.device)
        self.dtype = vector_dtype(kind)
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
            stored = vectors.to(self.torch.float16 if self.dtype == "<f2" else self.torch.float32)
            if not self.torch.isfinite(stored).all():
                raise SystemExit("an embedding has a value that is not a finite number; nothing more was written")
        return stored.cpu().numpy().astype(self.dtype).tobytes()


BGE = {"repo": "BAAI/bge-small-en-v1.5", "dim": 384, "max_tokens": 512,
       "query_instruction": "Represent this sentence for searching relevant passages: "}
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"   # the commit her laptop downloaded on 2026-12-16 (first use), so the weights cannot change


class BGESmall:
    """BGE-small-en-v1.5 (BAAI), the general-purpose encoder of the supervisor's hybrid retrieval (Aziz et al., Engineering Reports 2026, Section
    3.2): 384 numbers per text, the [CLS] vector of the last layer (its model card), cut at 512 tokens. A query gets the instruction the model card
    recommends for short-query-to-passage search; a passage is its text alone. Same interface as MedCPT: encode(items) returns little-endian bytes,
    float16 for passages (the index) and float32 for queries. Every vector is scaled to length 1, so the inner product a search uses is the cosine."""
    name, dim = "bge-small", BGE["dim"]

    def __init__(self, kind="article", device=None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.kind, self.repo = torch, kind, BGE["repo"]
        pin = {"revision": BGE_REVISION} if BGE_REVISION else {}
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo, **pin)
        self.model = AutoModel.from_pretrained(self.repo, **pin).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = model_precision(kind, self.device)
        if self.precision == "float16":
            self.model.half()
        self.model.to(self.device)
        self.dtype, self.max_tokens = vector_dtype(kind), BGE["max_tokens"]
        self.revision = revision_from_path(hf_hub_download(self.repo, "config.json", **pin))
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else None

    def document_input(self, chunk):
        return chunk["text"]

    def describe(self):
        return {"encoder": self.name, "model": self.repo, "revision": self.revision, "device": self.device, "gpu": self.gpu,
                "precision": self.precision, "max_tokens": self.max_tokens, "dim": self.dim, "vector": "[CLS] of the last layer",
                "input": "the chunk text" if self.kind == "article" else f"{BGE['query_instruction']!r} + the query"}

    def encode(self, items):
        if self.kind == "query":
            items = [BGE["query_instruction"] + text for text in items]
        with self.torch.no_grad():
            batch = self.tokenizer(items, truncation=True, padding=True, return_tensors="pt", max_length=self.max_tokens)
            vectors = self.model(**batch.to(self.device)).last_hidden_state[:, 0, :].float()
            vectors = vectors / vectors.norm(dim=1, keepdim=True)
            stored = vectors.to(self.torch.float16 if self.dtype == "<f2" else self.torch.float32)
            if not self.torch.isfinite(stored).all():
                raise SystemExit("an embedding has a value that is not a finite number; nothing more was written")
        return stored.cpu().numpy().astype(self.dtype).tobytes()


CROSS_ENCODER = {"repo": "ncbi/MedCPT-Cross-Encoder", "max_tokens": 512}


class MedCPTCrossEncoder:
    """The MedCPT cross-encoder (Jin et al. 2023): reads a [question, passage] pair together and returns one relevance number
    (the logit; higher = more relevant). Following its model card (read through a web search, not run here): a sequence
    classification model, pairs cut at 512 tokens. On a GPU it runs in float16 for speed (the authors' float32 is slower);
    the precision is recorded with the search."""
    name = "medcpt-cross-encoder"

    def __init__(self, device=None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.repo = torch, CROSS_ENCODER["repo"]
        pin = {"revision": REVISION["cross"]} if REVISION["cross"] else {}
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo, **pin)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.repo, **pin).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = model_precision("cross", self.device)
        if self.precision == "float16":
            self.model.half()
        self.model.to(self.device)
        self.revision = revision_from_path(hf_hub_download(self.repo, "config.json", **pin))
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else None

    def describe(self):
        return {"encoder": self.name, "model": self.repo, "revision": self.revision, "device": self.device, "gpu": self.gpu,
                "precision": self.precision, "max_tokens": CROSS_ENCODER["max_tokens"], "input": "[question, passage text]"}

    def score(self, query, passages):
        """One relevance number per passage for the question, in the order given."""
        with self.torch.no_grad():
            batch = self.tokenizer([[query, p] for p in passages], truncation=True, padding=True, return_tensors="pt",
                                   max_length=CROSS_ENCODER["max_tokens"]).to(self.device)
            logits = self.model(**batch).logits.squeeze(dim=1).float()
            if not self.torch.isfinite(logits).all():
                raise SystemExit("a cross-encoder score is not a finite number; nothing was written")
        return logits.cpu().tolist()
