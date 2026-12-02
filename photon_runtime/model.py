"""Load Photon 1.0 weights and compute per-template cold-path outputs on CPU."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file as load_np
from safetensors.torch import load_file
from sklearn.feature_extraction.text import HashingVectorizer
from transformers import AutoModel, AutoTokenizer, BertModel


@dataclass
class ColdOutputs:
    """Per-template outputs computed once, the first time a template is seen."""

    dense: np.ndarray  # [M, 384] reference (stock bge-small) embedding, L2-normalized
    hybrid: np.ndarray  # [M, 2944] dense + hashed n-gram features, L2-normalized
    z_sev34: np.ndarray
    z_yesno: np.ndarray
    z_src: np.ndarray


class HybridFeaturizer:
    """Stateless hybrid features: weighted [dense | word 1-2g | char_wb 3-5g | prefix-3-token 1-2g]."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.hv_word = HashingVectorizer(n_features=cfg["n_word"], ngram_range=(1, 2), norm="l2", alternate_sign=False)
        self.hv_char = HashingVectorizer(
            n_features=cfg["n_char"], analyzer="char_wb", ngram_range=(3, 5), norm="l2", alternate_sign=False
        )
        self.hv_pref = HashingVectorizer(n_features=cfg["n_prefix"], ngram_range=(1, 2), norm="l2", alternate_sign=False)

    def __call__(self, templates: list[str], dense: np.ndarray) -> np.ndarray:
        c = self.cfg
        clean = [t if t else "(empty)" for t in templates]
        prefixes = [" ".join(t.split()[:3]) for t in clean]
        H = np.hstack(
            [
                c["w_dense"] * dense,
                c["w_word_1_2gram"] * self.hv_word.transform(clean).toarray().astype(np.float32),
                c["w_char_wb_3_5gram"] * self.hv_char.transform(clean).toarray().astype(np.float32),
                c["w_prefix3_1_2gram"] * self.hv_pref.transform(prefixes).toarray().astype(np.float32),
            ]
        ).astype(np.float32)
        return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)


def resolve_model_dir(name_or_path: str | Path, revision: str | None = None, include_reproduction: bool = False) -> Path:
    """Local directory, or a Hugging Face repo id (e.g. "superloglabs/photon-1.0") downloaded to the HF cache."""
    p = Path(name_or_path).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    ignore = None if include_reproduction else ["reproduction/*"]
    return Path(snapshot_download(str(name_or_path), revision=revision, ignore_patterns=ignore))


class PhotonModel:
    """Scoring encoder + heads, reference encoder (shares layers 0-5), and adapter assets."""

    def __init__(self, model_dir: str | Path, num_threads: int | None = 1, upper_override: str | Path | None = None,
                 standardization: dict | None = None, revision: str | None = None) -> None:
        d = resolve_model_dir(model_dir, revision=revision, include_reproduction=upper_override is not None)
        self.dir = d
        self.config = json.loads((d / "photon_config.json").read_text())
        if num_threads is not None:
            torch.set_num_threads(num_threads)
        sc = self.config["scoring_encoder"]
        rc = self.config["reference_encoder"]

        self.tokenizer = AutoTokenizer.from_pretrained(d / sc["dir"])
        self.encoder: BertModel = AutoModel.from_pretrained(d / sc["dir"], attn_implementation=sc["attn_implementation"])
        self.encoder.eval()

        # Reference encoder = stock bge-small: shared embeddings + layers 0-5, stock layers 6-11.
        self.reference: BertModel = AutoModel.from_pretrained(d / sc["dir"])
        ref_sd = dict(self.encoder.state_dict())
        ref_sd.update(load_file(str(d / rc["upper_layers_file"])))
        self.reference.load_state_dict(ref_sd, assign=True)
        self.reference.eval()

        heads = load_file(str(d / self.config["heads"]["file"]))
        if upper_override is not None:
            # Swap in a different set of encoder layers 6-11 + heads (e.g. a leave-one-system-out fold).
            ov = load_file(str(upper_override))
            enc_sd = dict(self.encoder.state_dict())
            enc_sd.update({k: v for k, v in ov.items() if not k.startswith("heads.")})
            self.encoder.load_state_dict(enc_sd, assign=True)
            heads = {k[len("heads.") :]: v for k, v in ov.items() if k.startswith("heads.")}
        self.heads = heads
        self.std = dict(standardization or self.config["score_standardization"])
        self.featurizer = HybridFeaturizer(self.config["hybrid_features"])

        anc = load_np(str(d / self.config["anchors"]["file"]))
        self.anchor_dense = anc["source_fault_dense"]
        self.anchor_hybrid = anc["source_fault_hybrid"]

    @property
    def adapter_config(self) -> dict:
        return dict(self.config["adapter"])

    @staticmethod
    def _cls(model: BertModel, enc) -> torch.Tensor:
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)

    @torch.inference_mode()
    def raw_scores(self, templates: list[str], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (sev34, yesno, src_logit, dense_reference_emb) before standardization."""
        sc = self.config["scoring_encoder"]
        rc = self.config["reference_encoder"]
        h = self.heads
        s34s, yns, srcs, dens = [], [], [], []
        for i in range(0, len(templates), batch_size):
            batch = templates[i : i + batch_size]
            st = [t if t else "(empty)" for t in batch]
            enc = self.tokenizer(st, padding="max_length", truncation=True, max_length=sc["max_length"], return_tensors="pt")
            e = self._cls(self.encoder, enc)
            s34s.append((e @ h["sev34_head.weight"].T + h["sev34_head.bias"]).squeeze(-1).numpy())
            yns.append((e @ h["yesno_head.weight"].T + h["yesno_head.bias"]).squeeze(-1).numpy())
            srcs.append(((e @ h["src_dir.weight"].T).squeeze(-1) + h["src_biases"].mean()).numpy())
            rt = [t if t else "empty log line" for t in batch]
            renc = self.tokenizer(rt, padding=True, truncation=True, max_length=rc["max_length"], return_tensors="pt")
            dens.append(self._cls(self.reference, renc).numpy())
        f = np.float32
        return (np.concatenate(s34s).astype(f), np.concatenate(yns).astype(f), np.concatenate(srcs).astype(f),
                np.vstack(dens).astype(f))

    def cold_outputs(self, templates: list[str], batch_size: int = 64) -> ColdOutputs:
        s34, yn, src, dense = self.raw_scores(templates, batch_size)
        return self.cold_outputs_from_raw(templates, s34, yn, src, dense)

    def cold_outputs_from_raw(self, templates, s34, yn, src, dense) -> ColdOutputs:
        s = self.std
        k = s.get("scale", 2.0)
        z34 = (k * (s34 - s["sev34_mean"]) / (s["sev34_std"] + 1e-6)).astype(np.float32)
        zyn = (k * (yn - s["yn_mean"]) / (s["yn_std"] + 1e-6)).astype(np.float32)
        zsrc = (k * (src - s["src_mean"]) / (s["src_std"] + 1e-6)).astype(np.float32)
        return ColdOutputs(dense, self.featurizer(templates, dense), z34, zyn, zsrc)
