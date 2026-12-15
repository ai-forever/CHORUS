# lite / hard 路由器（router），作为 :8000 上的 HTTP 服务。
# 在仓库根目录构建：  docker build -f router/hf/Dockerfile -t chorus-router .
# 权重（约 19 GB）不在镜像中：其目录以卷的形式挂载到 /app/checkpoints/chorus-router。
FROM python:3.12-slim

# torch wheel 已包含 CUDA 库；宿主机需要 NVIDIA 驱动（cu130 需 >= 580）
# 和 nvidia-container-toolkit
ARG TORCH_VERSION=2.14.0
ARG TORCH_CUDA=cu130

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    ROUTER_CHECKPOINT=/app/checkpoints/chorus-router

WORKDIR /app
RUN pip install torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/${TORCH_CUDA}
COPY router/hf/requirements.txt .
RUN pip install -r requirements.txt

COPY router/ router/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import json,urllib.request,sys; sys.exit(json.load(urllib.request.urlopen('http://127.0.0.1:8000/health'))['status'] != 'ok')"
CMD ["uvicorn", "router.hf.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
