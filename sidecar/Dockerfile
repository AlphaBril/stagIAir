FROM python:3.12-slim

WORKDIR /app

# System deps: libgomp for onnxruntime, git for HF, build tools for llama-cpp-python
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 git build-essential cmake && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY download_models.py .

ARG HF_TOKEN=unknown
ENV HF_TOKEN=$HF_TOKEN

# Download / convert all models at build time so the image is self-contained
RUN python download_models.py --models-dir /models
COPY home.html .

COPY *.py .

EXPOSE 8978

CMD ["python", "main.py", "--port", "8978", "--host", "0.0.0.0"]
