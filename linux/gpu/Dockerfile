# The Cloud Run server with the second pass on an NVIDIA L4. The streaming recognizer stays on the processor.
FROM python:3.13-slim-trixie AS models
RUN pip install --no-cache-dir --root-user-action=ignore huggingface_hub==2.8.0
WORKDIR /app
COPY manifest.json ./
COPY tools tools
RUN tools/bootstrap_assets.sh && tools/bootstrap_assets.sh --second-pass

FROM python:3.13-slim-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev
WORKDIR /app
COPY solution solution
COPY linux linux
RUN ASR_ARCH=x86-64-v3 ASR_OUT=bin/avx2 linux/build.sh \
    && ASR_ARCH="x86-64-v4 -mavx512vnni" ASR_OUT=bin/avx512 linux/build.sh

FROM nvidia/cuda:12.8.1-base-ubuntu24.04 AS cuda
RUN apt-get update && apt-get install -y --no-install-recommends g++ cuda-nvcc-12-8 cuda-cudart-dev-12-8
COPY linux/gpu/decoder.cu ./
# The L4 has compute capability 8.9.
RUN nvcc -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC decoder.cu -o /libdecoder.so

FROM python:3.13-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 \
    && rm -rf /var/lib/apt/lists/* && useradd --system --no-create-home asr
WORKDIR /app
COPY nonstream/requirements.txt nonstream/requirements.txt
RUN pip install --no-cache-dir --root-user-action=ignore torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
    && grep -v '^mlx' nonstream/requirements.txt | pip install --no-cache-dir --root-user-action=ignore \
    -r /dev/stdin websockets==15.0.1
COPY --from=models --chown=asr /app/assets/model assets/model
COPY --from=build /app/linux/bin linux/bin
COPY manifest.json ./
COPY nonstream nonstream
COPY linux/session.py linux/cloud_run.py linux/second_pass.py linux/network.py linux/
COPY --from=cuda /libdecoder.so linux/gpu/
COPY linux/gpu/network.py linux/gpu/
USER asr
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp NS_DEVICE=cuda \
    ASR_THREADS=3 NS_THREADS=1 ASR_PIN=0 GOMP_SPINCOUNT=2000 OPENBLAS_NUM_THREADS=1
CMD ["python", "linux/cloud_run.py"]
