"""Zero-shot Binoculars detector (observer / performer LLM pair).

Adapted from the Binoculars method:
    Hans et al., "Spotting LLMs With Binoculars: Zero-Shot Detection of
    Machine-Generated Text", ICML 2024.
Please check the license of the official implementation before redistributing.
"""

import os
from typing import List, Optional, Union

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .metrics import entropy, perplexity

torch.set_grad_enabled(False)

# Thresholds selected with Falcon-7B / Falcon-7B-Instruct in bfloat16.
BINOCULARS_ACCURACY_THRESHOLD = 0.9015310749276843  # optimised for F1
BINOCULARS_FPR_THRESHOLD = 0.8536432310785527  # optimised for low false-positive rate

DEVICE_1 = "cuda:0" if torch.cuda.is_available() else "cpu"
DEVICE_2 = "cuda:1" if torch.cuda.device_count() > 1 else DEVICE_1


def _hf_token() -> Optional[str]:
    """Hugging Face token read from the environment (never hard-code it)."""
    return os.environ.get("HF_TOKEN") or None


def assert_tokenizer_consistency(model_id_1: str, model_id_2: str) -> None:
    """Binoculars requires both models to share exactly the same vocabulary."""
    token = _hf_token()
    identical = (
        AutoTokenizer.from_pretrained(model_id_1, token=token).vocab
        == AutoTokenizer.from_pretrained(model_id_2, token=token).vocab
    )
    if not identical:
        raise ValueError(f"Tokenizers are not identical for {model_id_1} and {model_id_2}.")


class Binoculars:
    """Compute Binoculars scores (lower = more likely AI-generated)."""

    def __init__(
        self,
        observer_name_or_path: str = "tiiuae/falcon-7b",
        performer_name_or_path: str = "tiiuae/falcon-7b-instruct",
        use_bfloat16: bool = True,
        max_token_observed: int = 512,
        threshold: Optional[float] = None,
        mode: Optional[str] = None,
    ) -> None:
        """Load a model pair and configure its document-level decision threshold.

        Prefer passing ``threshold`` calibrated for the current dataset/model pair.
        ``mode`` is retained only for backward compatibility with the original
        Falcon experiments; it must not be used to compare other model pairs.
        """
        if threshold is None and mode is None:
            raise ValueError(
                "A calibrated threshold must be provided. Pass threshold=...; "
                "legacy mode='low-fpr'/'accuracy' is only for the original Falcon setup."
            )
        assert_tokenizer_consistency(observer_name_or_path, performer_name_or_path)
        if threshold is not None:
            self.set_threshold(threshold)
        else:
            self.change_mode(mode)

        dtype = torch.bfloat16 if use_bfloat16 else torch.float32
        token = _hf_token()

        self.observer_model = AutoModelForCausalLM.from_pretrained(
            observer_name_or_path,
            device_map={"": DEVICE_1},
            trust_remote_code=True,
            torch_dtype=dtype,
            token=token,
        )
        self.performer_model = AutoModelForCausalLM.from_pretrained(
            performer_name_or_path,
            device_map={"": DEVICE_2},
            trust_remote_code=True,
            torch_dtype=dtype,
            token=token,
        )
        self.observer_model.eval()
        self.performer_model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(observer_name_or_path, token=token)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_token_observed = max_token_observed

    def set_threshold(self, threshold: float) -> None:
        """Set an explicit Binoculars decision threshold."""
        try:
            value = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold must be a finite number") from exc
        if not np.isfinite(value):
            raise ValueError("threshold must be a finite number")
        self.threshold = value

    def change_mode(self, mode: str) -> None:
        """Use an original Falcon threshold (legacy compatibility only)."""
        if mode == "low-fpr":
            self.set_threshold(BINOCULARS_FPR_THRESHOLD)
        elif mode == "accuracy":
            self.set_threshold(BINOCULARS_ACCURACY_THRESHOLD)
        else:
            raise ValueError(f"Invalid legacy mode: {mode}")

    def _tokenize(self, batch: List[str]) -> transformers.BatchEncoding:
        return self.tokenizer(
            batch,
            return_tensors="pt",
            padding="longest" if len(batch) > 1 else False,
            truncation=True,
            max_length=self.max_token_observed,
            return_token_type_ids=False,
        ).to(self.observer_model.device)

    @torch.inference_mode()
    def _get_logits(self, encodings: transformers.BatchEncoding):
        observer_logits = self.observer_model(**encodings.to(DEVICE_1)).logits
        performer_logits = self.performer_model(**encodings.to(DEVICE_2)).logits
        if DEVICE_1 != "cpu":
            torch.cuda.synchronize()
        return observer_logits, performer_logits

    def compute_score(self, input_text: Union[List[str], str]) -> Union[float, List[float]]:
        """Binoculars score = log-perplexity / cross-perplexity."""
        batch = [input_text] if isinstance(input_text, str) else input_text
        encodings = self._tokenize(batch)
        observer_logits, performer_logits = self._get_logits(encodings)

        ppl = perplexity(encodings, performer_logits)
        x_ppl = entropy(
            observer_logits.to(DEVICE_1),
            performer_logits.to(DEVICE_1),
            encodings.to(DEVICE_1),
            self.tokenizer.pad_token_id,
        )
        scores = (ppl / x_ppl).tolist()
        return scores[0] if isinstance(input_text, str) else scores

    def predict(self, input_text: Union[List[str], str]) -> Union[List[str], str]:
        """Binary zero-shot prediction from the selected threshold."""
        scores = np.array(self.compute_score(input_text))
        return np.where(
            scores < self.threshold,
            "Most likely AI-generated",
            "Most likely human-generated",
        ).tolist()
