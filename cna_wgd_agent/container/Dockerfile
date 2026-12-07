# Build separately after approving this dependency environment.
# docker build -t bioalgo-candidate:py312 -f container/Dockerfile container
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends time && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.5.3 scipy==1.18.1 scikit-learn==1.9.1
ENV PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /work
