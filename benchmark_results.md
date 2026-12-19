GPU: NVIDIA GeForce RTX 4060 Laptop GPU | Images: 35 test images x 10 repeats | Input: 640x640

| Backend | Preprocess (ms) | Inference (ms) | Postprocess (ms) | End-to-end (ms) | p95 (ms) | FPS |
|---|---|---|---|---|---|---|
| PyTorch FP32 (CUDA) | 2.94 | 6.38 | 1.3 | 11.88 | 16.81 | **84.2** |
| PyTorch FP16 (CUDA) | 2.87 | 6.41 | 1.34 | 11.99 | 16.97 | **83.4** |
| PyTorch FP32 (CPU) | 2.55 | 115.42 | 0.64 | 119.66 | 136.5 | **8.4** |
| ONNX Runtime (CPU) | 3.69 | 56.67 | 1.24 | 63.38 | 66.26 | **15.8** |
| ONNX Runtime DirectML (GPU, inference only) | - | 5.59 | - | - | 5.99 | **178.9** |
