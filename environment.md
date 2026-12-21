# Runtime

Local measurements used Python 3.12.14 on Windows with a GeForce RTX 3070 (8 GB). The first run used torch 2.10.0+cu128, NumPy 2.5.5, SciPy 1.18.1, psutil 7.2.2 and Requests 2.34.2. Pillow 13.0.0 is available for optical checks. The wheel flavor for a CPU-only replay can be selected using the [PyTorch installer](https://pytorch.org/get-started/locally/).

Example for a clean environment, selected for compatibility with the recorded release family

```sh
python -m pip install numpy==2.5.5 scipy==1.18.1 requests==2.34.2 psutil==7.2.2 pillow==13.0.0
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

For GPU training select a compatible CUDA PyTorch build instead. A temperature query through nvidia-smi, a process allocation ceiling and a stop marker called PAUSE in the project directory guard the local training runs. GPU times are wall durations reported by the driver program after initialization. Power readings are point samples. No electricity or wear cost is inferred. No Colab compute units, purchases or online submissions were used in the pilot.
