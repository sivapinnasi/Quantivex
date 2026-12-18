"""Quality, latency, and throughput evaluation for original vs. quantized models."""

from dataclasses import dataclass
import time
from typing import Callable, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EvaluationReport:
    """Comparison of original and quantized model quality, latency, and throughput."""

    output_mse: float
    output_mae: float
    max_output_deviation: float
    cosine_similarity: float
    prediction_agreement: Optional[float]
    original_latency_ms_median: float
    original_latency_ms_p95: float
    quantized_latency_ms_median: float
    quantized_latency_ms_p95: float
    quantized_throughput_sps: float
    custom_metric_original: Optional[float] = None
    custom_metric_quantized: Optional[float] = None


def _measure_latency_ms(
    model: nn.Module, inputs: torch.Tensor, warmup: int = 3, trials: int = 20
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(inputs)
        latencies = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _ = model(inputs)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def evaluate_models(
    original_model: nn.Module,
    quantized_model: nn.Module,
    inputs: torch.Tensor,
    metric_fn: Optional[Callable[[torch.Tensor], float]] = None,
) -> EvaluationReport:
    """Evaluate output MSE, MAE, max deviation, cosine similarity, agreement, and latency."""
    original_model.eval()
    quantized_model.eval()
    with torch.no_grad():
        orig_out = original_model(inputs)
        quant_out = quantized_model(inputs)
        diff = orig_out - quant_out
        mse = float(torch.mean(diff ** 2).item())
        mae = float(torch.mean(diff.abs()).item())
        max_dev = float(diff.abs().max().item())
        cos_sim = float(
            F.cosine_similarity(orig_out.flatten(), quant_out.flatten(), dim=0).item()
        )
        agreement: Optional[float] = None
        if orig_out.ndim >= 2 and orig_out.shape[-1] > 1:
            agreement = float(
                (orig_out.argmax(dim=-1) == quant_out.argmax(dim=-1))
                .float()
                .mean()
                .item()
            )
        c_orig = float(metric_fn(orig_out)) if metric_fn else None
        c_quant = float(metric_fn(quant_out)) if metric_fn else None

    orig_med, orig_p95 = _measure_latency_ms(original_model, inputs)
    quant_med, quant_p95 = _measure_latency_ms(quantized_model, inputs)
    batch_size = int(inputs.shape[0]) if inputs.ndim >= 1 else 1
    throughput = (batch_size / (quant_med / 1000.0)) if quant_med > 0 else 0.0

    return EvaluationReport(
        output_mse=mse,
        output_mae=mae,
        max_output_deviation=max_dev,
        cosine_similarity=cos_sim,
        prediction_agreement=agreement,
        original_latency_ms_median=orig_med,
        original_latency_ms_p95=orig_p95,
        quantized_latency_ms_median=quant_med,
        quantized_latency_ms_p95=quant_p95,
        quantized_throughput_sps=throughput,
        custom_metric_original=c_orig,
        custom_metric_quantized=c_quant,
    )
