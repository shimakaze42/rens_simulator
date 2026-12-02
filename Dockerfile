# Hugging Face Spaces (Docker SDK, free "CPU basic" hardware) or any Docker host.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface TORCH_HOME=/home/user/.cache/torch \
    DATA_DIR=/home/user/data HOST=0.0.0.0 PORT=7860 \
    DEPTH_MODEL=depthpro2-b PYTHONUNBUFFERED=1
WORKDIR /home/user/app

RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements-cpu.txt .
RUN pip install --no-cache-dir --user -r requirements-cpu.txt
RUN git clone --depth 1 https://github.com/apple-aiml-research/ml-depth-pro-2.git repo \
    && pip install --no-cache-dir --user -e repo

COPY --chown=user . .
# Fetch weights at build time so the first photo does not wait for them.
RUN python -c "import app; app.load_model()" || true
RUN python -c "import edges; edges._matte_model()" || true

EXPOSE 7860
CMD ["python", "app.py"]
