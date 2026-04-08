#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for football domain conditional perplexity evaluation.

This task evaluates P(answer | prompt). The model returns a total loglikelihood
for the full target string, which is length-dependent. To make scores comparable
across samples with different answer lengths, we return (loglikelihood, length)
and use lm-eval's weighted_perplexity aggregation:

    exp(-sum(loglikelihood) / sum(length))

The length here is a lightweight pseudo-token count that works for both Chinese
and Latin text without relying on a tokenizer at metric time.
"""

import re
from typing import Any, Dict


# Match units for a tokenizer-free length approximation:
# - individual CJK characters
# - alphanumeric chunks (English words/numbers)
# - any non-whitespace symbol as a fallback
_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")


def _target_text(doc: Dict[str, Any]) -> str:
    """Extract target answer text from supported record formats."""
    conversations = doc.get("conversations")
    if isinstance(conversations, list) and len(conversations) >= 2:
        second = conversations[1]
        if isinstance(second, dict):
            value = second.get("value")
            if isinstance(value, str):
                return value

    for key in ("response", "answer", "output", "response_chosen"):
        value = doc.get(key)
        if isinstance(value, str) and value.strip():
            return value

    return ""


def _pseudo_token_len(text: str) -> int:
    """Count pseudo tokens; always return at least 1 to avoid zero division."""
    if not isinstance(text, str):
        return 1
    n = len(_TOKEN_PATTERN.findall(text))
    return max(1, n)


def process_results(doc: Dict[str, Any], results):
    """Return multiple quantitative metrics for lm-eval.

    For output_type=loglikelihood, results is typically:
        [(loglikelihood, is_greedy)]

    Returned metrics:
    - perplexity: length-normalized conditional PPL (recommended for comparison)
    - raw_loglikelihood: mean conditional log-likelihood per sample
    - avg_target_len: mean pseudo-token length of target answers
    """
    ll, _ = results[0]
    target = _target_text(doc)
    tgt_len = _pseudo_token_len(target)

    # `perplexity` expects tuple(loglikelihood, weight) when paired with
    # `weighted_perplexity` aggregation.
    # For non-normalized perplexity we intentionally expose raw ll and derive
    # exp(-mean_ll) in the runner script to avoid bootstrap overflow in lm-eval.
    return {
        "perplexity": (ll, tgt_len),
        "raw_loglikelihood": ll,
        "avg_target_len": tgt_len,
    }
