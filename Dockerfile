# The web UI in one image, using OpenRouter. See "On a server" in README.md.
#
#   docker compose up -d --build

FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.14-slim
COPY --from=build /venv /venv
# llama.cpp is not in this image. For a local model, point LOCAL_LLM_URL at a server you run and add
# "local" to T2L_WEB_BACKENDS.
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 T2L_HOST=0.0.0.0 T2L_PORT=8765 T2L_WEB_BACKENDS=openrouter
WORKDIR /tmp
USER nobody
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['T2L_PORT'] + '/api/health', timeout=4)"]
CMD ["t2l", "web", "--no-browser"]