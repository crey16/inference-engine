# Setting up the CUDA desktop (RTX 3070)

Goal: build and test the engine on the desktop with the same commands as on the Mac, plus
CUDA. Recommended: **Ubuntu inside WSL2** on Windows. It is real Linux, so CMake, the tests and
the Python tools work unchanged, and WSL2 passes the GPU through to Linux.

## 1. Windows side
1. Windows 11, or Windows 10 build 19044 or later (used here: 19045). Virtualization must be on:
   on AMD boards that is **SVM Mode** in the BIOS. Task Manager > Performance > CPU shows
   "Virtualization: Enabled".
2. Install the latest **NVIDIA Game Ready or Studio driver for Windows**. This driver also
   serves WSL2. Do **not** install an NVIDIA Linux driver inside WSL later.
3. In PowerShell (as administrator): `wsl --install -d Ubuntu-24.04`, reboot, create the
   Linux user.
4. On a PC with 16 GB of RAM, create `%UserProfile%\.wslconfig`, then run `wsl --shutdown`:
   ```ini
   [wsl2]
   memory=9GB
   swap=16GB
   ```
   Converting the 1.7B model is tight in the default (half the RAM), and 12 GB left Windows
   itself short. Run one heavy job (conversion, big build, 1.7B test) at a time.
5. Optional: VS Code with the "WSL" extension, then `code .` from inside WSL.

## 2. Inside WSL (Ubuntu)
```sh
nvidia-smi                       # must list the RTX 3070; if not, fix the Windows driver first
sudo apt update && sudo apt install -y build-essential cmake git python3-venv
```
Install the CUDA toolkit: NVIDIA's "CUDA Toolkit" download page, Linux > x86_64 > Ubuntu > 24.04 >
deb (network). Follow its steps for adding the repository, but install only the parts without a
driver, in a version not newer than the one `nvidia-smi` prints (here 13.1):
```sh
sudo apt install -y cuda-compiler-13-1 cuda-cudart-dev-13-1 cuda-nsight-compute-13-1 cuda-nsight-systems-13-1
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
nvcc --version                   # the compiler
```
(`apt` must not list a package like `nvidia-driver-...`. The separate WSL-Ubuntu repository is
deprecated.)

## 3. The project
```sh
git clone https://github.com/crey16/inference-engine && cd inference-engine && git checkout dev
cmake -S . -B build && cmake --build build -j && ctest --test-dir build -LE slow
```
This first build is CPU-only; it checks the x86 path (scalar `dot`).
With CUDA (the tests then run on both devices, the GPU ones as `gpu/...`):
```sh
cmake -S . -B build-cuda -DENGINE_CUDA=ON && cmake --build build-cuda -j 4
ctest --test-dir build-cuda -LE slow
```
Then the models (downloads again, about 3.7 GB; or copy `models/` over from the Mac):
```sh
python3 -m venv .venv && source .venv/bin/activate && pip install -r tools/requirements.txt
python tools/export_weights.py --model HuggingFaceTB/SmolLM2-135M --out models/smollm2-135m
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-f16
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q8 --q8
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q4 --q4
```
(The same lines with `HuggingFaceTB/SmolLM2-1.7B-Instruct` / `models/smollm2-1.7b-instruct`
for the large model; the slow tests expect all of these directories.) Then
`ctest --test-dir build` (all tests) and `engine verify` should pass as on the Mac. The 8-bit
and 4-bit kernels also have scalar fallbacks, so the x86 build checks them too.

**Memory.** The model files stay in Linux's file cache, which Windows sees as used memory. With 16 GB,
run the 1.7B CPU tests one at a time under a limit that also counts cached files (slower, since
weights are read from disk again, but Windows keeps its memory):
```sh
sudo systemd-run --wait --pipe --uid=$(id -u) -p MemoryMax=5G -p WorkingDirectory=$PWD \
    build/engine_real_model_test --gtest_filter='Q8Models.*'
echo 1 | sudo tee /proc/sys/vm/drop_caches     # give the cache back at any time
```
`engine verify` is for float32 and float16 models. Real 8-bit and 4-bit models fail it by design
(`docs/int8.md`); check those with `engine compare <float32 model> <quantized model> <text>`.

## 4. Useful facts
- RTX 3070: Ampere, compute capability **8.6** (`CMAKE_CUDA_ARCHITECTURES=86`), 8 GB GDDR6,
  about **448 GB/s** memory bandwidth, 46 streaming multiprocessors.
- Decode ceiling for 1.7B in float16: 448 / 3.42 = about 130 tokens/s, if every byte is read
  once per token at full bandwidth.
- Profilers: Nsight Systems (`nsys`, timeline) and Nsight Compute (`ncu`, per kernel). Under
  WSL, `ncu` may need GPU performance counters enabled in the NVIDIA Control Panel on Windows.
- llama.cpp with CUDA for comparison: build it from source with `-DGGML_CUDA=ON` (the
  Homebrew package is Mac-only).
