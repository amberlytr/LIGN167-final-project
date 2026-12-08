"""Model loading and per-model specs for the attribution pipeline (mBERT only for now)."""
from __future__ import annotations
from dataclasses import dataclass
import torch

MBERT_NAME = "bert-base-multilingual-cased"
GPT_NAME = "ai-forever/mGPT"

NO_SPACE_LANGS = frozenset({"zh", "ja"})


def gpt_separator(lang: str) -> str:
    """Text placed between the prefix and the answer for mGPT: empty for languages written without spaces."""
    return "" if lang in NO_SPACE_LANGS else " "


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tag: str          # filesystem tag, "mbert"
    n_layers: int     # 12 for mBERT
    n_neurons: int    # 3072 for mBERT (FF intermediate size)
    pad_id: int
    mask_id: int
    cls_id: int
    sep_id: int

    def ff_module(self, model, layer: int) -> torch.nn.Module:
        """Return the FF intermediate module of `layer` whose output is post-GELU activations."""
        return model.bert.encoder.layer[layer].intermediate


@dataclass(frozen=True)
class GptSpec:
    name: str
    tag: str          # filesystem tag, "mgpt"
    n_layers: int
    n_neurons: int
    eos_id: int
    pad_id: int

    def ff_module(self, model, layer: int) -> torch.nn.Module:
        """Return the MLP activation module of `layer`; its output is post-GELU activations."""
        return model.transformer.h[layer].mlp.act


def model_tag(model_name: str) -> str:
    if "bert-base-multilingual" in model_name:
        return "mbert"
    if "mgpt" in model_name.lower():
        return "mgpt"
    raise NotImplementedError(f"model not supported yet: {model_name}")


def model_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


def load(name: str = MBERT_NAME, dtype: torch.dtype = torch.float32,
         device: str | None = None):
    """Load (model, tokenizer, spec). Returns a BertForMaskedLM in eval mode with all parameters frozen.
    device None means "cuda" if torch.cuda.is_available() else "cpu"."""
    model_tag(name)

    from transformers import BertForMaskedLM, BertTokenizerFast

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = BertTokenizerFast.from_pretrained(name)
    model = BertForMaskedLM.from_pretrained(name, dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    spec = ModelSpec(
        name=name,
        tag=model_tag(name),
        n_layers=model.config.num_hidden_layers,
        n_neurons=model.config.intermediate_size,
        pad_id=tokenizer.pad_token_id,
        mask_id=tokenizer.mask_token_id,
        cls_id=tokenizer.cls_token_id,
        sep_id=tokenizer.sep_token_id,
    )
    return model, tokenizer, spec


def load_gpt(name: str = GPT_NAME, dtype: torch.dtype = torch.float32, device: str | None = None,
             local_files_only: bool = False):
    """Load (model, tokenizer, spec) for a causal LM. Returns the model in eval mode with all parameters frozen.
    device None means "cuda" if torch.cuda.is_available() else "cpu"."""
    model_tag(name)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype,
                                                 local_files_only=local_files_only,
                                                 use_safetensors=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    cfg = model.config
    spec = GptSpec(
        name=name,
        tag=model_tag(name),
        n_layers=cfg.n_layer,
        n_neurons=getattr(cfg, "n_inner", None) or 4 * cfg.n_embd,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    )
    return model, tokenizer, spec
