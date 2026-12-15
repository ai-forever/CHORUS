ARG VLLM_IMAGE=vllm/vllm-openai:v0.33.0
FROM ${VLLM_IMAGE}

WORKDIR /app
COPY router/vllm/serve_vllm.sh /app/router/vllm/serve_vllm.sh

ENV ROUTER_CHECKPOINT=/app/checkpoints/chorus-router PORT=8001
EXPOSE 8001
ENTRYPOINT ["/bin/bash", "/app/router/vllm/serve_vllm.sh"]
