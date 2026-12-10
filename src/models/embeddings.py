"""Text encoders for retrieval.

MedCPT (Jin et al. 2023, Bioinformatics 39(11):btad651): two BERT-base encoders trained contrastively on PubMed search logs, one
for articles and one for queries. Following the model cards (ncbi/MedCPT-Article-Encoder, ncbi/MedCPT-Query-Encoder): an article
is given as a [title, text] pair and cut at 512 tokens, and a text's embedding is the vector of the
first ([CLS]) token of the last layer (768 numbers). Article and query embeddings are compared by inner product, as in MedCPT's
own retrieval and in the base paper's corpus notebook (a flat inner-product index).

On a GPU the encoders run in half precision (float16) for speed; the precision is recorded with the index. torch and
transformers are imported only when an encoder is built, so the rest of the code (and its tests) does not need them."""
import os

MEDCPT = {"article": "ncbi/MedCPT-Article-Encoder", "query": "ncbi/MedCPT-Query-Encoder", "dim": 768,
          "max_tokens": {"article": 512, "query": 512}}       # the authors' retriever (dmis-lab/RAG2 retriever/query_encode.py, max_length=512) cuts
                                                                    # every query at 512 tokens: a reasoning query is long (the model card's 64 is for short queries)
REVISION = {"article": "d05a736da4bb84ee4057b7f7999485be6ed85465", "query": None, "cross": None}
# the model commits: "article" is the one the committed index was built with (data/processed/index/report.json, a test keeps them equal), so a rebuild
# uses the same weights; "query" and "cross" are None (the latest) until the commits of her searches are read from a search's .json and pinned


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


CROSS_ENCODER = {"repo": "ncbi/MedCPT-Cross-Encoder", "max_tokens": 512}


class MedCPTCrossEncoder:
    """The MedCPT cross-encoder (Jin et al. 2023): reads a [question, passage] pair together and returns one relevance number
    (the logit; higher = more relevant). Following its model card (read through a web search, not run here): a sequence
    classification model, pairs cut at 512 tokens. On a GPU it runs in float16; the precision is recorded with the search."""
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
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device)
        self.precision = "float16" if self.device == "cuda" else "float32"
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
