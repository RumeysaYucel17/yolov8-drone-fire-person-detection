"""Inference speed benchmark for the trained YOLOv8 drone fire/person model.

Exports the PyTorch weights to ONNX (and TensorRT FP16 when available) and measures
latency / FPS of every backend on the same test images. Results are written to
benchmark_results.md and benchmark_results.json.

Usage:
    python benchmark.py --weights runs/detect/Deney3_YOLOv8s_LR/weights/best.pt \
                        --images dataset/test/images --repeats 5
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def bench(model, images, repeats, warmup=10, **kw):
    for i in range(warmup):
        model.predict(images[i % len(images)], verbose=False, **kw)
    e2e, infer, pre, post = [], [], [], []
    for _ in range(repeats):
        for img in images:
            t0 = time.perf_counter()
            r = model.predict(img, verbose=False, **kw)[0]
            e2e.append((time.perf_counter() - t0) * 1000)
            pre.append(r.speed["preprocess"])
            infer.append(r.speed["inference"])
            post.append(r.speed["postprocess"])
    e2e.sort()
    return {
        "runs": len(e2e),
        "preprocess_ms": round(statistics.mean(pre), 2),
        "inference_ms": round(statistics.mean(infer), 2),
        "postprocess_ms": round(statistics.mean(post), 2),
        "end_to_end_ms": round(statistics.mean(e2e), 2),
        "p95_ms": round(e2e[int(len(e2e) * 0.95)], 2),
        "fps": round(1000 / statistics.mean(e2e), 1),
        "inference_fps": round(1000 / statistics.mean(infer), 1),
    }


def bench_onnx_directml(onnx_path, imgsz, iters=300):
    """Raw ONNX Runtime + DirectML inference latency (the backend used by the Qt/C++ app)."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return None
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return None
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["DmlExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(20):
        sess.run(None, {name: x})
    t = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - t0) * 1000)
    t.sort()
    m = statistics.mean(t)
    return {"runs": iters, "preprocess_ms": "-", "inference_ms": round(m, 2), "postprocess_ms": "-",
            "end_to_end_ms": "-", "p95_ms": round(t[int(iters * 0.95)], 2), "fps": round(1000 / m, 1),
            "inference_fps": round(1000 / m, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    images = sorted(str(p) for p in Path(args.images).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert images, "no images found"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    results = {"gpu": gpu, "cpu": platform.processor(), "images": len(images), "imgsz": args.imgsz, "backends": {}}

    pt = YOLO(args.weights)
    if gpu:
        results["backends"]["PyTorch FP32 (CUDA)"] = bench(pt, images, args.repeats, device=0)
        results["backends"]["PyTorch FP16 (CUDA)"] = bench(pt, images, args.repeats, device=0, half=True)
    results["backends"]["PyTorch FP32 (CPU)"] = bench(pt, images, max(1, args.repeats // 5), device="cpu")

    onnx_path = pt.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False)
    onnx = YOLO(onnx_path, task="detect")
    results["backends"]["ONNX Runtime (CPU)"] = bench(onnx, images, max(1, args.repeats // 5), device="cpu")
    dml = bench_onnx_directml(onnx_path, args.imgsz)
    if dml:
        results["backends"]["ONNX Runtime DirectML (GPU, inference only)"] = dml

    if gpu:
        try:
            import tensorrt  # noqa: F401  (skip export cleanly when TensorRT is not installed)
            engine_path = YOLO(args.weights).export(format="engine", imgsz=args.imgsz, half=True, device=0)
            trt = YOLO(engine_path, task="detect")
            results["backends"]["TensorRT FP16"] = bench(trt, images, args.repeats, device=0)
        except Exception as e:  # TensorRT is optional
            results["tensorrt_error"] = str(e)

    Path("benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        f"GPU: {gpu or '-'} | Images: {len(images)} test images x {args.repeats} repeats | Input: {args.imgsz}x{args.imgsz}",
        "",
        "| Backend | Preprocess (ms) | Inference (ms) | Postprocess (ms) | End-to-end (ms) | p95 (ms) | FPS |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results["backends"].items():
        lines.append(
            f"| {name} | {r['preprocess_ms']} | {r['inference_ms']} | {r['postprocess_ms']} | "
            f"{r['end_to_end_ms']} | {r['p95_ms']} | **{r['fps']}** |"
        )
    Path("benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
