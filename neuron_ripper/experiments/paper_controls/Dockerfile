FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

# Triton builds its small CUDA driver launcher with gcc on first use.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
RUN python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1 packaging==25.0 \
    && python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
        torch==2.5.1+cu121 torchvision==0.20.1+cu121
# The original worker used GPTQModel's Torch quantizer and Triton decoder.
# Build the pure-Python package without GPU access; no external CUDA kernels are needed.
RUN python -m pip install --no-build-isolation numpy==1.26.4 pandas==2.2.3 \
        pyarrow==19.0.1 datasets==3.6.0 transformers==4.51.3 tokenizers==0.21.4 \
        safetensors==0.7.0 accelerate==1.12.0 huggingface-hub==0.36.0 \
        filelock==3.19.1 protobuf==6.33.1 pillow==11.3.0 threadpoolctl==3.8.0 \
        sentencepiece==0.2.1 triton==3.1.0 gptqmodel==2.2.0 \
    && python -c "from gptqmodel import GPTQModel; import triton"
ENV PYTHONPATH=/work HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /work
ENTRYPOINT ["python"]
