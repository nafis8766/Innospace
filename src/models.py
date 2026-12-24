"""Model loading, parameter counting, and CPU latency benchmarking."""

from __future__ import annotations

import statistics
import time
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TEACHER_MODEL_NAME = "csebuetnlp/banglabert"
STUDENT_MODEL_NAME = "csebuetnlp/banglabert_small"
NUM_LABELS = 3


def load_tokenizer(model_name: str = TEACHER_MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def build_classifier(model_name: str, num_labels: int = NUM_LABELS, seed: int | None = None):
    """Instantiate a sequence classifier with deterministic head initialization."""
    if seed is not None:
        torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def benchmark_cpu_latency(
    model: torch.nn.Module,
    tokenizer,
    texts: List[str],
    max_length: int = 128,
    n_warmup: int = 20,
    n_measure: int = 100,
    num_threads: int = 4,
) -> Dict[str, float]:
    """Measure single-sentence CPU inference latency (ms/sample) on real normalized texts."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    orig_device = next(model.parameters()).device
    model_cpu = model.to("cpu")
    model_cpu.eval()

    sample_texts = texts[: (n_warmup + n_measure)]
    encoded = [
        tokenizer(
            t,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        for t in sample_texts
    ]

    latencies_ms: List[float] = []
    with torch.inference_mode():
        for i, batch in enumerate(encoded):
            t0 = time.perf_counter()
            _ = model_cpu(**batch)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if i >= n_warmup:
                latencies_ms.append(elapsed_ms)

    model.to(orig_device)
    torch.set_num_threads(prev_threads)

    return {
        "mean_ms": float(statistics.mean(latencies_ms)),
        "median_ms": float(statistics.median(latencies_ms)),
        "std_ms": float(statistics.stdev(latencies_ms)) if len(latencies_ms) > 1 else 0.0,
        "p95_ms": float(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))]),
        "n_samples": len(latencies_ms),
        "num_threads": int(num_threads),
    }
