# Both recognizers for Cloud Run. The build context holds only the files that deploy.sh selects.
FROM python:3.13-slim-trixie AS models
RUN pip install --no-cache-dir --root-user-action=ignore huggingface_hub==2.8.0
WORKDIR /app
COPY manifest.json ./
COPY tools tools
# Public files at the revision in manifest.json. The script checks every SHA-256.
RUN tools/bootstrap_assets.sh && tools/bootstrap_assets.sh --second-pass

FROM python:3.13-slim-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev
WORKDIR /app
COPY solution solution
COPY linux linux
# Cloud Run guarantees AVX2 only. session.py picks the build when the container starts.
RUN ASR_ARCH=x86-64-v3 ASR_OUT=bin/avx2 linux/build.sh \
    && ASR_ARCH="x86-64-v4 -mavx512vnni" ASR_OUT=bin/avx512 linux/build.sh

FROM python:3.13-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 \
    && rm -rf /var/lib/apt/lists/* && useradd --system --no-create-home asr
WORKDIR /app
COPY nonstream/requirements.txt nonstream/requirements.txt
RUN grep -v '^mlx' nonstream/requirements.txt | pip install --no-cache-dir --root-user-action=ignore \
    -r /dev/stdin websockets==15.0.1
COPY --from=models --chown=asr /app/assets/model assets/model
COPY --from=build /app/linux/bin linux/bin
COPY manifest.json ./
COPY nonstream nonstream
COPY linux/session.py linux/cloud_run.py linux/second_pass.py linux/network.py linux/
USER asr
# For two virtual processors. deploy.sh sets the threads for more. The streaming text needs one thread and no waiting for others. The second pass
# uses both at a lower priority. Threads that wait give the processor back soon. No fixed places.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    ASR_THREADS=1 NS_THREADS=2 ASR_PIN=0 GOMP_SPINCOUNT=2000 OPENBLAS_NUM_THREADS=1
CMD ["python", "linux/cloud_run.py"]
