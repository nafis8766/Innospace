"""End-to-end training, distillation, benchmarking, and evaluation pipeline."""

from __future__ import annotations

import copy
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

from src.data import inspect_obvious_load, load_and_clean_sentnob
from src.losses import compute_student_loss
from src.models import (
    STUDENT_MODEL_NAME,
    TEACHER_MODEL_NAME,
    benchmark_cpu_latency,
    build_classifier,
    count_parameters,
    load_tokenizer,
)


@dataclass
class ExperimentConfig:
    seeds: Tuple[int, ...] = (42, 43, 44)
    max_length: int = 128
    batch_size: int = 32
    teacher_lr: float = 3e-5
    teacher_epochs: int = 5
    student_lr: float = 5e-5
    student_epochs: int = 6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    alpha: float = 0.5
    t_candidates: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    output_dir: str = "."
    use_amp: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentNoBDataset(Dataset):
    """Tokenized SentNoB dataset with optional cached teacher logits."""

    def __init__(
        self,
        encodings: Dict[str, List[List[int]]],
        labels: List[int],
        teacher_logits: Optional[np.ndarray] = None,
    ) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels
        self.teacher_logits = teacher_logits

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item: Dict[str, object] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": int(self.labels[idx]),
        }
        if self.teacher_logits is not None:
            item["teacher_logits"] = self.teacher_logits[idx].tolist()
        return item


class CollatorWithTeacher:
    """Dynamic padding collator preserving optional teacher_logits tensor."""

    def __init__(self, tokenizer) -> None:
        self.base_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        has_teacher = "teacher_logits" in features[0]
        teacher_logits = None
        if has_teacher:
            teacher_logits = torch.tensor(
                [f.pop("teacher_logits") for f in features], dtype=torch.float32
            )
        labels = torch.tensor([f.pop("labels") for f in features], dtype=torch.long)
        batch = self.base_collator(features)
        batch["labels"] = labels
        if teacher_logits is not None:
            batch["teacher_logits"] = teacher_logits
        return batch


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> Dict[str, object]:
    preds = probs.argmax(axis=-1)
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    per_class = [float(x) for x in f1_score(labels, preds, average=None, labels=[0, 1, 2])]
    acc = float(accuracy_score(labels, preds))
    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class_f1": {"0": per_class[0], "1": per_class[1], "2": per_class[2]},
    }


def compute_calibration_stats(
    logits: np.ndarray,
    labels: np.ndarray,
    temperatures: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute top-class probability, entropy, NLL, ECE, and agreement vs gold."""
    t_tensor = torch.tensor(logits, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    probs_t1 = torch.softmax(t_tensor, dim=-1)
    top_probs_t1, preds_t1 = probs_t1.max(dim=-1)
    nll = float(torch.nn.functional.nll_loss(torch.log(probs_t1.clamp_min(1e-12)), y_tensor).item())
    acc = float((preds_t1 == y_tensor).float().mean().item())

    # Expected Calibration Error (ECE) with equal-width confidence bins
    conf_np = top_probs_t1.numpy()
    corr_np = (preds_t1 == y_tensor).numpy().astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf_np >= bin_edges[i]) & (conf_np <= bin_edges[i + 1])
        else:
            mask = (conf_np >= bin_edges[i]) & (conf_np < bin_edges[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(corr_np[mask].mean()) - float(conf_np[mask].mean()))

    by_temp = {}
    for temp in temperatures:
        p_t = torch.softmax(t_tensor / temp, dim=-1)
        top_p = p_t.max(dim=-1).values
        ent = -(p_t * torch.log(p_t.clamp_min(1e-12))).sum(dim=-1)
        by_temp[str(int(temp) if float(temp).is_integer() else temp)] = {
            "avg_top_prob": float(top_p.mean().item()),
            "median_top_prob": float(top_p.median().item()),
            "avg_entropy": float(ent.mean().item()),
        }

    return {
        "accuracy": acc,
        "nll": nll,
        "ece": float(ece),
        "avg_top_prob_T1": float(top_probs_t1.mean().item()),
        "median_top_prob_T1": float(top_probs_t1.median().item()),
        "by_temperature": by_temp,
    }


@torch.inference_mode()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    amp_enabled = use_amp and device.type == "cuda"
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def save_test_predictions(
    path: Path,
    row_ids: List[int],
    gold_labels: np.ndarray,
    logits: np.ndarray,
) -> Dict[str, object]:
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    preds = probs.argmax(axis=-1)
    df = pd.DataFrame(
        {
            "row_id": row_ids,
            "prob_0": probs[:, 0],
            "prob_1": probs[:, 1],
            "prob_2": probs[:, 2],
            "pred_label": preds,
            "gold_label": gold_labels.astype(int),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    # Verify saved file produces exact matching metrics
    reloaded = pd.read_csv(path)
    recomputed_probs = reloaded[["prob_0", "prob_1", "prob_2"]].to_numpy()
    metrics = compute_metrics(reloaded["gold_label"].to_numpy(), recomputed_probs)
    assert np.array_equal(reloaded["pred_label"].to_numpy(), recomputed_probs.argmax(axis=-1))
    return metrics


def train_model(
    model_name: str,
    train_dataset: SentNoBDataset,
    val_loader: DataLoader,
    collator: CollatorWithTeacher,
    device: torch.device,
    seed: int,
    lr: float,
    epochs: int,
    batch_size: int,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    use_amp: bool,
    mode: str = "S1",
    temperature: float = 1.0,
    alpha: float = 0.5,
    scale_kl_by_t2: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, object]]:
    """Train teacher (mode='S1') or student (S1-S4) and select best checkpoint on Val macro-F1."""
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    model = build_classifier(model_name, num_labels=3, seed=seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_f1 = -1.0
    best_epoch = -1
    best_val_metrics: Dict[str, object] = {}
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            t_logits = batch["teacher_logits"].to(device) if "teacher_logits" in batch else None

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = compute_student_loss(
                mode=mode,
                student_logits=outputs.logits.float(),
                gold_labels=labels,
                teacher_logits=t_logits.float() if t_logits is not None else None,
                temperature=temperature,
                alpha=alpha,
                scale_kl_by_t2=scale_kl_by_t2,
            )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.item())
            n_batches += 1

        val_logits, val_labels = predict_logits(model, val_loader, device, use_amp=use_amp)
        val_probs = torch.softmax(torch.tensor(val_logits, dtype=torch.float32), dim=-1).numpy()
        val_metrics = compute_metrics(val_labels, val_probs)
        train_loss = total_loss / max(1, n_batches)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "val_macro_f1": best_val_f1,
        "val_accuracy": best_val_metrics["accuracy"],
        "val_per_class_f1": best_val_metrics["per_class_f1"],
        "history": history,
    }


def run_full_experiment(cfg: ExperimentConfig | None = None) -> Dict[str, object]:
    if cfg is None:
        cfg = ExperimentConfig()

    out_dir = Path(cfg.output_dir)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # Part A: Audit and clean dataset
    obvious_info = inspect_obvious_load()
    data = load_and_clean_sentnob()
    tokenizer = load_tokenizer(TEACHER_MODEL_NAME)
    collator = CollatorWithTeacher(tokenizer)

    def encode_df(df: pd.DataFrame) -> Dict[str, List[List[int]]]:
        return tokenizer(
            df["text"].tolist(),
            truncation=True,
            max_length=cfg.max_length,
        )

    train_enc = encode_df(data.train)
    val_enc = encode_df(data.val)
    test_enc = encode_df(data.test)

    train_labels = data.train["label"].tolist()
    val_labels = data.val["label"].tolist()
    test_labels = data.test["label"].tolist()
    test_row_ids = data.test["row_id"].tolist()
    test_texts = data.test["text"].tolist()

    train_ds_plain = SentNoBDataset(train_enc, train_labels)
    val_ds = SentNoBDataset(val_enc, val_labels)
    test_ds = SentNoBDataset(test_enc, test_labels)

    train_eval_loader = DataLoader(train_ds_plain, batch_size=64, shuffle=False, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collator)

    # 1. Train Teacher (csebuetnlp/banglabert)
    print("\n=== Training Teacher (csebuetnlp/banglabert) ===")
    teacher_seed = cfg.seeds[0]
    teacher_model, teacher_train_info = train_model(
        model_name=TEACHER_MODEL_NAME,
        train_dataset=train_ds_plain,
        val_loader=val_loader,
        collator=collator,
        device=device,
        seed=teacher_seed,
        lr=cfg.teacher_lr,
        epochs=cfg.teacher_epochs,
        batch_size=cfg.batch_size,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        max_grad_norm=cfg.max_grad_norm,
        use_amp=cfg.use_amp,
        mode="S1",
    )
    teacher_params = count_parameters(teacher_model)
    teacher_latency = benchmark_cpu_latency(teacher_model, tokenizer, test_texts, max_length=cfg.max_length)
    print(
        f"Teacher best_epoch={teacher_train_info['best_epoch']} | "
        f"val_macro_f1={teacher_train_info['val_macro_f1']:.4f} | "
        f"params={teacher_params['total_params']:,} | cpu_median={teacher_latency['median_ms']:.2f}ms"
    )

    # Extract teacher logits on Train and Val (Test logits cached but NOT evaluated until end!)
    teacher_train_logits, y_train_np = predict_logits(teacher_model, train_eval_loader, device, use_amp=cfg.use_amp)
    teacher_val_logits, y_val_np = predict_logits(teacher_model, val_loader, device, use_amp=cfg.use_amp)
    teacher_test_logits, y_test_np = predict_logits(teacher_model, test_loader, device, use_amp=cfg.use_amp)

    train_cal = compute_calibration_stats(teacher_train_logits, y_train_np, cfg.t_candidates)
    val_cal = compute_calibration_stats(teacher_val_logits, y_val_np, cfg.t_candidates)
    print(
        f"Teacher avg top prob (T=1): train={train_cal['avg_top_prob_T1']:.4f} vs "
        f"val={val_cal['avg_top_prob_T1']:.4f} | train_acc={train_cal['accuracy']:.4f}, val_acc={val_cal['accuracy']:.4f}"
    )

    # Free teacher VRAM before student experiments
    del teacher_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_ds_distill = SentNoBDataset(train_enc, train_labels, teacher_logits=teacher_train_logits)

    # 2. Tune temperature T on validation using S3 and first seed
    print("\n=== Tuning Temperature T on Validation (S3, seed={}) ===".format(cfg.seeds[0]))
    temp_tuning = {}
    best_t = None
    best_t_f1 = -1.0
    s3_first_seed_models: Dict[float, Tuple[torch.nn.Module, Dict[str, object]]] = {}

    for temp in cfg.t_candidates:
        model_t, info_t = train_model(
            model_name=STUDENT_MODEL_NAME,
            train_dataset=train_ds_distill,
            val_loader=val_loader,
            collator=collator,
            device=device,
            seed=cfg.seeds[0],
            lr=cfg.student_lr,
            epochs=cfg.student_epochs,
            batch_size=cfg.batch_size,
            weight_decay=cfg.weight_decay,
            warmup_ratio=cfg.warmup_ratio,
            max_grad_norm=cfg.max_grad_norm,
            use_amp=cfg.use_amp,
            mode="S3",
            temperature=temp,
            alpha=cfg.alpha,
            scale_kl_by_t2=True,
        )
        t_key = str(int(temp) if float(temp).is_integer() else temp)
        temp_tuning[t_key] = {
            "temperature": float(temp),
            "best_epoch": info_t["best_epoch"],
            "val_macro_f1": info_t["val_macro_f1"],
            "val_accuracy": info_t["val_accuracy"],
        }
        print(f"  S3 T={t_key}: val_macro_f1={info_t['val_macro_f1']:.4f} (epoch {info_t['best_epoch']})")
        if info_t["val_macro_f1"] > best_t_f1:
            best_t_f1 = info_t["val_macro_f1"]
            best_t = float(temp)
        s3_first_seed_models[float(temp)] = (model_t, info_t)

    assert best_t is not None
    print(f"Selected T* = {best_t} (val_macro_f1={best_t_f1:.4f})")

    # Keep only the selected T* first-seed S3 model in memory; discard others
    selected_s3_seed0_model, selected_s3_seed0_info = s3_first_seed_models.pop(best_t)
    s3_first_seed_models.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Validation-only ablation for Part D(1): S3 at T=8 without T^2 scaling
    print("\n=== Validation Diagnostic: S3 at T=8 without T^2 (Part D.1) ===")
    no_t2_model, no_t2_info = train_model(
        model_name=STUDENT_MODEL_NAME,
        train_dataset=train_ds_distill,
        val_loader=val_loader,
        collator=collator,
        device=device,
        seed=cfg.seeds[0],
        lr=cfg.student_lr,
        epochs=cfg.student_epochs,
        batch_size=cfg.batch_size,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        max_grad_norm=cfg.max_grad_norm,
        use_amp=cfg.use_amp,
        mode="S3",
        temperature=8.0,
        alpha=cfg.alpha,
        scale_kl_by_t2=False,
    )
    print(f"  S3 (T=8, no T^2) val_macro_f1={no_t2_info['val_macro_f1']:.4f}")
    del no_t2_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Train all students (S1, S2, S3, S4) across 3 seeds and keep trained models for final Test eval
    #    (Test set is NOT evaluated until all training and checkpoint selection are finished.)
    student_models_and_info: List[Tuple[str, int, torch.nn.Module, Dict[str, object]]] = []

    for mode in ("S1", "S2", "S3", "S4"):
        temp_for_mode = best_t if mode in ("S3", "S4") else 1.0
        for seed in cfg.seeds:
            if mode == "S3" and seed == cfg.seeds[0]:
                model_s = selected_s3_seed0_model
                info_s = selected_s3_seed0_info
            else:
                print(f"\n=== Training {mode} (seed={seed}, T={temp_for_mode}) ===")
                ds_for_mode = train_ds_plain if mode == "S1" else train_ds_distill
                model_s, info_s = train_model(
                    model_name=STUDENT_MODEL_NAME,
                    train_dataset=ds_for_mode,
                    val_loader=val_loader,
                    collator=collator,
                    device=device,
                    seed=seed,
                    lr=cfg.student_lr,
                    epochs=cfg.student_epochs,
                    batch_size=cfg.batch_size,
                    weight_decay=cfg.weight_decay,
                    warmup_ratio=cfg.warmup_ratio,
                    max_grad_norm=cfg.max_grad_norm,
                    use_amp=cfg.use_amp,
                    mode=mode,
                    temperature=temp_for_mode,
                    alpha=cfg.alpha,
                    scale_kl_by_t2=True,
                )
            print(
                f"  {mode} seed={seed}: best_epoch={info_s['best_epoch']} | "
                f"val_macro_f1={info_s['val_macro_f1']:.4f}"
            )
            # Keep on CPU until final Test evaluation to save GPU memory
            model_s_cpu = model_s.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            student_models_and_info.append((mode, seed, model_s_cpu, info_s))

    # Measure student parameters and CPU latency on trained student models (first seed per mode)
    student_params = count_parameters(student_models_and_info[0][2])
    student_latency_by_mode = {}
    for mode, seed, model_s_cpu, _ in student_models_and_info:
        if seed == cfg.seeds[0]:
            student_latency_by_mode[mode] = benchmark_cpu_latency(
                model_s_cpu, tokenizer, test_texts, max_length=cfg.max_length
            )
    student_latency = student_latency_by_mode["S1"]

    # 5. ALL choices are fixed -> Evaluate Teacher and all Students on Test ONCE
    print("\n=== Final Test Evaluation (All Choices Fixed) ===")
    teacher_pred_file = "predictions/teacher_seed42.csv"
    teacher_test_metrics = save_test_predictions(
        out_dir / teacher_pred_file, test_row_ids, y_test_np, teacher_test_logits
    )
    print(
        f"Teacher test_macro_f1={teacher_test_metrics['macro_f1']:.4f} | "
        f"test_acc={teacher_test_metrics['accuracy']:.4f}"
    )

    student_runs_records = []
    for mode, seed, model_s_cpu, info_s in student_models_and_info:
        model_s_dev = model_s_cpu.to(device)
        s_test_logits, s_y_test = predict_logits(model_s_dev, test_loader, device, use_amp=cfg.use_amp)
        model_s_dev.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        pred_rel_path = f"predictions/{mode}_seed{seed}.csv"
        s_test_metrics = save_test_predictions(
            out_dir / pred_rel_path, test_row_ids, s_y_test, s_test_logits
        )
        temp_used = best_t if mode in ("S3", "S4") else None
        rec = {
            "mode": mode,
            "seed": int(seed),
            "temperature": temp_used,
            "best_epoch": int(info_s["best_epoch"]),
            "val_macro_f1": float(info_s["val_macro_f1"]),
            "val_accuracy": float(info_s["val_accuracy"]),
            "val_per_class_f1": info_s["val_per_class_f1"],
            "test_macro_f1": float(s_test_metrics["macro_f1"]),
            "test_accuracy": float(s_test_metrics["accuracy"]),
            "test_per_class_f1": s_test_metrics["per_class_f1"],
            "history": info_s["history"],
            "predictions_file": pred_rel_path,
        }
        student_runs_records.append(rec)
        print(
            f"  {mode} (seed={seed}): test_macro_f1={rec['test_macro_f1']:.4f} | "
            f"test_acc={rec['test_accuracy']:.4f}"
        )

    # Aggregate student summary statistics (mean +/- sample std with ddof=1)
    student_summary = {}
    for mode in ("S1", "S2", "S3", "S4"):
        runs = [r for r in student_runs_records if r["mode"] == mode]
        val_f1s = np.array([r["val_macro_f1"] for r in runs], dtype=np.float64)
        test_f1s = np.array([r["test_macro_f1"] for r in runs], dtype=np.float64)
        test_accs = np.array([r["test_accuracy"] for r in runs], dtype=np.float64)
        class_f1_means = {
            c: float(np.mean([r["test_per_class_f1"][c] for r in runs]))
            for c in ("0", "1", "2")
        }
        student_summary[mode] = {
            "val_macro_f1_mean": float(val_f1s.mean()),
            "val_macro_f1_std": float(val_f1s.std(ddof=1)),
            "test_macro_f1_mean": float(test_f1s.mean()),
            "test_macro_f1_std": float(test_f1s.std(ddof=1)),
            "test_accuracy_mean": float(test_accs.mean()),
            "test_accuracy_std": float(test_accs.std(ddof=1)),
            "test_per_class_f1_mean": class_f1_means,
            "seeds": [int(r["seed"]) for r in runs],
            "test_macro_f1_per_seed": [float(x) for x in test_f1s],
        }
        print(
            f"SUMMARY {mode}: test_macro_f1 = {student_summary[mode]['test_macro_f1_mean']:.4f} "
            f"+/- {student_summary[mode]['test_macro_f1_std']:.4f}"
        )

    results = {
        "config": asdict(cfg),
        "obvious_load": obvious_info,
        "audit": data.audit,
        "teacher": {
            "model_name": TEACHER_MODEL_NAME,
            "seed": int(teacher_seed),
            "params": teacher_params,
            "cpu_latency_ms": teacher_latency,
            "best_epoch": int(teacher_train_info["best_epoch"]),
            "val_macro_f1": float(teacher_train_info["val_macro_f1"]),
            "val_accuracy": float(teacher_train_info["val_accuracy"]),
            "val_per_class_f1": teacher_train_info["val_per_class_f1"],
            "history": teacher_train_info["history"],
            "calibration": {
                "train": train_cal,
                "val": val_cal,
            },
            "test_macro_f1": float(teacher_test_metrics["macro_f1"]),
            "test_accuracy": float(teacher_test_metrics["accuracy"]),
            "test_per_class_f1": teacher_test_metrics["per_class_f1"],
            "predictions_file": teacher_pred_file,
        },
        "temperature_tuning": temp_tuning,
        "selected_T": float(best_t),
        "no_t2_ablation_val": {
            "mode": "S3",
            "temperature": 8.0,
            "scale_kl_by_t2": False,
            "seed": int(cfg.seeds[0]),
            "best_epoch": int(no_t2_info["best_epoch"]),
            "val_macro_f1": float(no_t2_info["val_macro_f1"]),
            "val_accuracy": float(no_t2_info["val_accuracy"]),
        },
        "students": {
            "model_name": STUDENT_MODEL_NAME,
            "params": student_params,
            "cpu_latency_ms": student_latency,
            "cpu_latency_by_mode": student_latency_by_mode,
            "runs": student_runs_records,
            "summary": student_summary,
        },
    }

    results_path = out_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {results_path}")
    return results


if __name__ == "__main__":
    run_full_experiment()
