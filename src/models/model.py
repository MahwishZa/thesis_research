"""The answering models and their client (OpenRouter's chat API; plain Python, no package needed).

The models of this study (agreed by the researcher, 2026-12-03; the third model is GPT-4o-mini since 2026-12-04, "Use gpt-4o-mini instead"):
  llama-3.1-8b-instruct          Meta; the cheap reader used to choose the retrieval method; closest to the paper's Llama-3-8B
  mistral-small-3.2-24b-instruct Mistral AI; the Mistral representative
  gpt-4o-mini-2024-07-18         OpenAI; the small model of the GPT-4o family, a cheaper stand-in for the base paper's GPT-4o backbone
                                 (GPT-4o itself costs about $7 per closed-book test run, more than the budget; a reported deviation;
                                 the dated snapshot is pinned so that the model cannot change under the study)
All three run in the same setting: temperature 0, seed 0, at most 2,048 output tokens (the paper states no limit; the researcher, 2026-12-07: "extend the limit to one that is suitable for strong LLMs"; the researcher: "the GPT-4o model must run in
the same setting as the other two LLMs"; then "Use gpt-4o-mini instead")
Each model is pinned to one host endpoint ("route", with no fallback), so that every answer of a run comes from the same host
and precision. The researcher chose fp8 hosts with seed support for the two open models (2026-12-04: "Yes, fp8 for all three"),
from her `python -m src.main models --endpoints` listing of 2026-12-04. GPT-4o-mini is pinned to OpenAI's own endpoint (tag "openai",
seed supported ✔ the same listing; no fallback).

The base paper (RAG², Sohn et al., NAACL 2025, Table 2) uses Llama-3-8B-Instruct, Meerkat-7B and GPT-4o as backbones. OpenRouter
no longer lists Llama-3-8B-Instruct (checked 2026-12-03), so the hosted open model here is Llama-3.1-8B-Instruct, the same
family and size in a newer version (not in the paper: a reported deviation). The paper's own Llama-3-8B-Instruct is run separately
on MedQA once its host is decided. Decoding is greedy (temperature 0), as in the paper (Appendix A.3). Every call costs credit,
so a run needs --allow-paid. `python -m src.main models` prints the price and availability before anything is spent."""
import argparse
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request

from src.utils import get_logger, load_env

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
MODELS = {
    # Pinned endpoints and their prices per million tokens in / out (her listing, 2026-12-04); the host is also recorded per answer.
    "llama-3.1-8b-instruct": {"id": "meta-llama/llama-3.1-8b-instruct", "temperature": 0.0, "seed": 0, "max_tokens": 2048,
                              "route": ["deepinfra/fp8"]},                                # $0.02 / $0.04
    "mistral-small-3.2-24b-instruct": {"id": "mistralai/mistral-small-3.2-24b-instruct", "temperature": 0.0, "seed": 0, "max_tokens": 2048,
                                       "route": ["deepinfra/fp8/flex"]},                  # $0.06 / $0.16
    "gpt-4o-mini-2024-07-18": {"id": "openai/gpt-4o-mini-2024-07-18", "temperature": 0.0, "seed": 0, "max_tokens": 2048,
                          "route": ["openai"]},                                           # $0.15 / $0.60 (her listing, 2026-12-04)
}
SHORT = {"llama-3.1-8b-instruct": "llama", "mistral-small-3.2-24b-instruct": "mistral", "gpt-4o-mini-2024-07-18": "gpt"}      # a model in the names of run folders
KEY_NAME = "OPENROUTER_API_KEY"
RETRY_CODES = {408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}     # 520-524: Cloudflare's errors in front of a host (a DeepInfra
                                                                                  # 520 once stopped a paid run at 726 of 1,272, 2026-12-08)
LONGEST_WAIT = 300            # seconds: a Retry-After longer than this is not waited out in one go
MODERATION = re.compile(r"moderation|flagged", re.I)


class ApiError(RuntimeError):
    """An error that retrying did not fix (wrong key, no credit, unknown model ...): the run stops and can be resumed."""


class Refused(RuntimeError):
    """The host's content moderation refused this one question: it is saved as an invalid answer and the run goes on."""


def api_key():
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise SystemExit(f"no API key: put the line {KEY_NAME}=<your key> in the .env file next to README.md")
    return key


def chat_request(cfg, text, logprobs=False):
    """The request body: one user message (the paper's prompt has no system message), greedy decoding. With `logprobs` the host is also
    asked for the log-probability of every generated token (the labels of the RAG² filter need the perplexity of the reasoning)."""
    body = {"model": cfg["id"], "messages": [{"role": "user", "content": text}], "max_tokens": cfg["max_tokens"],
            "temperature": cfg["temperature"], "seed": cfg["seed"]}
    if logprobs:
        body["logprobs"] = True
    if cfg.get("route"):
        body["provider"] = {"order": cfg["route"], "allow_fallbacks": False}       # only the pinned host may answer
    return body


def chat_reply(r):
    """The text, finish reason, host and token counts of an answer."""
    if r.get("error") and not r.get("choices"):
        detail = json.dumps(r["error"])[:500]
        raise (Refused if MODERATION.search(detail) else ApiError)(f"error in the answer: {detail}")
    choice = (r.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = r.get("usage") or {}
    reply = {"text": msg.get("content") or "", "finish_reason": "refusal" if msg.get("refusal") else choice.get("finish_reason"),
             "served_by": f"{r.get('model')}@{r.get('provider')}", "tokens_in": usage.get("prompt_tokens"),
             "tokens_out": usage.get("completion_tokens")}
    logprobs = [t.get("logprob") for t in ((choice.get("logprobs") or {}).get("content") or [])]
    if logprobs and all(isinstance(x, (int, float)) for x in logprobs):
        reply["logprob_sum"], reply["logprob_tokens"] = round(sum(logprobs), 6), len(logprobs)      # the perplexity is exp(-sum / tokens)
    return reply


RATE_LIMIT_RETRIES = 20       # a host that says "too many requests" (429) is waited out for about half an hour before the run stops


def wait_seconds(retry_after, default):
    """The wait a Retry-After header asks for (a number of seconds), at most LONGEST_WAIT; `default` when there is none or it is not a number
    (the header may also be a date)."""
    try:
        return min(LONGEST_WAIT, max(0.0, float(retry_after)))
    except (TypeError, ValueError):
        return default


def transient_error(reply):
    """Why a reply that came with HTTP 200 is a passing failure of the host worth asking again (OpenRouter reports a host's failure in the body:
    an "error" with a retryable code and no answer, or an answer that ended with finish_reason "error"), or None."""
    if not isinstance(reply, dict):
        return None
    choices = reply.get("choices") or []
    error = reply.get("error")
    if error and not choices:
        code = error.get("code") if isinstance(error, dict) else None
        try:
            code = int(code)
        except (TypeError, ValueError):
            return None
        return f"error {code} in the answer: {json.dumps(error)[:300]}" if code in RETRY_CODES else None
    if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason") == "error":
        return f"the host failed while answering: {json.dumps(choices[0].get('error') or {})[:300]}"
    return None


def post_json(url, head, body, retries=6, timeout=180, log=None):
    """POST with retries for busy or failing servers (honouring Retry-After): `retries` retries with waits of 2, 4, 8 ... up to 60 s; a 429 (the host
    is rate-limiting) is waited out longer, up to RATE_LIMIT_RETRIES retries with waits up to 120 s, because it usually clears by itself. A refusal by
    the host's content moderation raises Refused; any other error raises ApiError at once. A reply whose body reports a passing failure of the host
    (transient_error) is retried like a busy server; when it never clears, ApiError (the run stops and resumes; nothing broken is saved)."""
    data = json.dumps(body).encode("utf-8")
    attempt, limit = 0, retries
    while True:
        try:
            req = urllib.request.Request(url, data=data, headers=head, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                reply = json.loads(r.read().decode("utf-8"))
            problem = transient_error(reply)
            if problem is None:
                return reply
            if attempt >= limit:
                raise ApiError(f"{problem} (after {limit} retries)")
            wait, why = min(60, 2 ** (attempt + 1)), problem
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code == 403 and MODERATION.search(detail):
                raise Refused(f"refused by the host's content moderation (HTTP 403: {detail})") from None
            if e.code == 429:
                limit = max(limit, RATE_LIMIT_RETRIES)
            if e.code not in RETRY_CODES or attempt >= limit:
                raise ApiError(f"HTTP {e.code}: {detail}") from None
            wait = wait_seconds(e.headers.get("Retry-After") if e.headers else None, min(120 if e.code == 429 else 60, 2 ** (attempt + 1)))
            why = f"HTTP {e.code}: {detail[:400]}"
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, ValueError) as e:     # ValueError: a reply that is not JSON
            if attempt >= limit:
                raise ApiError(f"network error: {e}") from None
            wait = min(60, 2 ** (attempt + 1))
            why = f"{type(e).__name__}: {e}"[:300]
        if log:
            log.warning(f"retry {attempt + 1}/{limit} in {wait:.0f} s ({why})")
        time.sleep(wait)
        attempt += 1


class Client:
    def __init__(self, name, log=None, logprobs=False, route=None):
        """`route` replaces the model's pinned host (used only to label the RAG² filter on a host that returns log-probabilities)."""
        self.cfg = {**MODELS[name], "route": [route]} if route else MODELS[name]
        self.key, self.log, self.logprobs = api_key(), log, logprobs

    def ask(self, text):
        head = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        return chat_reply(post_json(CHAT_URL, head, chat_request(self.cfg, text, self.logprobs), log=self.log))


def open_paid_client(model, allow_paid, env_file, log, **client_options):
    """The client of a paid run, made the same way by every command that spends credit: it refuses unless --allow-paid was given, reads the
    key from the .env file (a warning names the lines that are not NAME=value, never their text) and returns Client(model, log, ...)."""
    if not allow_paid:
        raise SystemExit(f"{model} costs credit. Nothing was sent. Add --allow-paid only if you mean to pay.")
    unusable = load_env(env_file)
    if unusable:
        log.warning(f"{env_file}: lines {unusable} are not NAME=value and were skipped")
    return Client(model, log, **client_options)


def per_million(model, kind):
    """The listed price of one token of `kind` ("prompt" or "completion") in dollars per million tokens, or None."""
    value = ((model or {}).get("pricing") or {}).get(kind)
    return None if value in (None, "") else round(float(value) * 1e6, 4)


def model_rows(listing):
    """One row per model of MODELS: found on OpenRouter or not, its price per million tokens (input, output) and context length."""
    by_id = {m.get("id"): m for m in listing.get("data", [])}
    return [{"model": name, "id": cfg["id"], "found": cfg["id"] in by_id, "usd_per_million_in": per_million(by_id.get(cfg["id"]), "prompt"),
             "usd_per_million_out": per_million(by_id.get(cfg["id"]), "completion"), "context": (by_id.get(cfg["id"]) or {}).get("context_length")}
            for name, cfg in MODELS.items()]


def search_rows(listing, text):
    """Every listed model whose id or name contains `text` (any case), sorted by id, with its price and context length."""
    text = text.lower()
    found = [m for m in listing.get("data", []) if text in str(m.get("id", "")).lower() or text in str(m.get("name", "")).lower()]
    return [{"id": m["id"], "name": m.get("name"), "usd_per_million_in": per_million(m, "prompt"),
             "usd_per_million_out": per_million(m, "completion"), "context": m.get("context_length")}
            for m in sorted(found, key=lambda m: m["id"])]


def endpoint_rows(reply):
    """One row per host of a model from OpenRouter's endpoint listing: host, its exact endpoint tag (what a route pins), precision,
    price per million tokens, context, and whether the host takes a seed and returns log-probabilities."""
    return [{"provider": e.get("provider_name"), "tag": e.get("tag"), "quantization": e.get("quantization"), "usd_per_million_in": per_million(e, "prompt"),
             "usd_per_million_out": per_million(e, "completion"), "context": e.get("context_length"),
             "seed": "seed" in (e.get("supported_parameters") or []), "logprobs": "logprobs" in (e.get("supported_parameters") or [])}
            for e in ((reply.get("data") or {}).get("endpoints") or [])]


def models_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main models", description="Price and availability of the answering models "
                                 "on OpenRouter (a free, public listing: no key, no credit).")
    ap.add_argument("--search", default=None, help="also list every model whose id or name contains this text, e.g. llama-3")
    ap.add_argument("--endpoints", action="store_true", help="also list the hosts of each model: precision, price, seed support")
    a = ap.parse_args(argv)
    log = get_logger("models")
    with urllib.request.urlopen(MODELS_URL, timeout=60) as r:
        listing = json.loads(r.read().decode("utf-8"))
    if a.search:
        rows = search_rows(listing, a.search)
        log.info(f"{len(rows)} models on OpenRouter match {a.search!r}:")
        for row in rows:
            log.info(f"  {row['id']:48s} $ per million tokens in {row['usd_per_million_in']}, out {row['usd_per_million_out']}; "
                     f"context {row['context']}")
    for row in model_rows(listing):
        state = "available" if row["found"] else "NOT FOUND on OpenRouter"
        log.info(f"{row['model']:30s} {row['id']:42s} {state}; $ per million tokens in {row['usd_per_million_in']}, "
                 f"out {row['usd_per_million_out']}; context {row['context']}")
        if a.endpoints and row["found"]:
            with urllib.request.urlopen(f"{MODELS_URL}/{row['id']}/endpoints", timeout=60) as r:
                for e in endpoint_rows(json.loads(r.read().decode("utf-8"))):
                    log.info(f"    host {e['provider']!s:18s} tag {e['tag']!s:22s} precision {e['quantization']!s:8s} "
                             f"$ in {e['usd_per_million_in']}, "
                             f"out {e['usd_per_million_out']}; context {e['context']}; seed {'yes' if e['seed'] else 'no'}; "
                             f"log-probabilities {'yes' if e['logprobs'] else 'no'}")
    return 0
