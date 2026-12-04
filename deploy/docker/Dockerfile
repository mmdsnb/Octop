# syntax=docker/dockerfile:1
# =============================================================================
# Octop — 多阶段 Docker 构建
#
# 阶段 1: 构建 React/TypeScript 前端
# 阶段 2: Python 运行时 + 预构建前端
#
# 用法（在仓库根目录执行，构建上下文为根目录）:
#   docker build -f deploy/docker/Dockerfile -t octop:latest .
#   docker run -d -p 8088:8088 --shm-size=1g -v octop-data:/data/.octop -e HOME=/data octop:latest
#
# --shm-size=1g 是启用远程桌面所必需的。Docker 默认 /dev/shm 只有 64MB，Xvnc 会起不来。
# compose 文件里已经写了 shm_size: 1gb。
#
# 国内加速（可选，需 BuildKit，deploy/docker/docker_build.sh 默认已开启）:
#   PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
#   PIP_TRUSTED_HOST=mirrors.cloud.tencent.com \
#   NPM_REGISTRY=https://mirrors.cloud.tencent.com/npm/ \
#   APT_MIRROR=mirrors.cloud.tencent.com \
#   bash deploy/docker/docker_build.sh
#
# 或直接传 build-arg:
#   docker build \
#     -f deploy/docker/Dockerfile \
#     --build-arg PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
#     --build-arg PIP_TRUSTED_HOST=mirrors.cloud.tencent.com \
#     --build-arg NPM_REGISTRY=https://mirrors.cloud.tencent.com/npm/ \
#     --build-arg APT_MIRROR=mirrors.cloud.tencent.com \
#     -t octop:latest .
#
# 内存不足 4GB 的构建机可以追加 --build-arg NODE_MAX_OLD_SPACE_SIZE=1024
# （默认 4096，只是上限，不会预占）。
#
# 或使用 Compose:
#   docker compose -f deploy/docker/docker-compose.yml up -d
#
# 默认 OCTOP_IMAGE_VARIANT=full：虚拟桌面、系统浏览器、本地向量和 OCR 都在镜像里，
# 桌面不会启动，用户在控制台确认后才启用。桌面安装已经带上 Chromium，不再另下
# Playwright 浏览器。lite 去掉这些重依赖，镜像更小，发布标签是 :<version>-lite。
# 运行时带 Node.js 20（node / npm / npx），供依赖 Node 的技能使用。
# Laya 不打进镜像：CPU 版 PyTorch 加多语言检查点大约要 4 GB 磁盘、约 2 GB 内存。
# =============================================================================

# ---------------------------------------------------------------------------
# 阶段 1 — 前端构建
# ---------------------------------------------------------------------------
FROM node:20-slim AS frontend-builder

ARG NPM_REGISTRY=
# Vite 生产打包在 rendering chunks 时峰值接近 2GB。2048 会在 GC 压力下以
# 退出码 134（V8 heap out of memory）中止，同一次矩阵里有的架构过、有的不过。
# 4096 与 `make build-frontend`、fnos-build-fpk 一致。这是上限，不会预占。
# 内存不足 4GB 的机器用 --build-arg NODE_MAX_OLD_SPACE_SIZE=1024 调低。
ARG NODE_MAX_OLD_SPACE_SIZE=4096
WORKDIR /build/dashboard

COPY dashboard/package.json dashboard/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm,sharing=locked \
    set -eu; \
    if [ -n "$NPM_REGISTRY" ]; then npm config set registry "$NPM_REGISTRY"; fi; \
    npm ci --no-audit \
    || { echo "npm ci failed — retrying clean"; rm -rf node_modules; npm ci --no-audit; }; \
    test -x node_modules/.bin/vite

COPY dashboard/ ./

RUN mkdir -p ../src/octop/dashboard

# 镜像构建跳过完整 tsc；生产打包由 vite/esbuild 完成（使用 lockfile 中的 vite，不用 npx）
RUN NODE_ENV=production NODE_OPTIONS="--max-old-space-size=${NODE_MAX_OLD_SPACE_SIZE}" npm run build:docker


# ---------------------------------------------------------------------------
# 阶段 2 — Python 运行时
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

LABEL maintainer="OrcaKit Team"
LABEL org.opencontainers.image.title="Octop"
LABEL org.opencontainers.image.description="Smarter self-hosted AI assistant — multi-user, multi-agent."
LABEL org.opencontainers.image.source="https://github.com/TencentCloud/orca"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/data \
    OCTOP_BIND_HOST=0.0.0.0 \
    OCTOP_PORT=8088 \
    OCTOP_LOG_LEVEL=info \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

ARG PIP_INDEX_URL=
ARG PIP_TRUSTED_HOST=
ARG APT_MIRROR=

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    if [ -n "$APT_MIRROR" ]; then \
        printf 'Types: deb\nURIs: https://%s/debian\nSuites: trixie trixie-updates\nComponents: main contrib non-free non-free-firmware\n\nTypes: deb\nURIs: https://%s/debian-security\nSuites: trixie-security\nComponents: main contrib non-free non-free-firmware\n' \
            "$APT_MIRROR" "$APT_MIRROR" > /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
        libffi-dev \
        libgl1 \
        libglib2.0-0 \
        curl \
        git \
        patch \
        postgresql-client \
        ripgrep \
    && rm -rf /var/lib/apt/lists/*

# 技能和专家 shell 会调用 node / npm / npx。从前端构建阶段复用 Node 20。
# Docker 拷贝会展开软链接，因此 npm / npx 在这里按原路径重建。
COPY --from=frontend-builder /usr/local/bin/node /usr/local/bin/node
COPY --from=frontend-builder /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && node --version && npm --version && npx --version

COPY --from=ghcr.io/astral-sh/uv:0.7 /uv /uvx /bin/

WORKDIR /app

# 先安装锁定依赖，仅改源码时可复用此层缓存。
# full：桌面、本地向量、OCR。lite：只留运行所需的 browser extra。
ARG OCTOP_IMAGE_VARIANT=full
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$PIP_INDEX_URL" ]; then \
        export UV_INDEX_URL="$PIP_INDEX_URL"; \
        if [ -n "$PIP_TRUSTED_HOST" ]; then export UV_INSECURE_HOST="$PIP_TRUSTED_HOST"; fi; \
    fi \
    && case "$OCTOP_IMAGE_VARIANT" in \
         full|lite) ;; \
         *) echo "OCTOP_IMAGE_VARIANT must be full or lite" >&2; exit 1 ;; \
       esac \
    && apt-get update && apt-get install -y --no-install-recommends build-essential \
    && if [ "$OCTOP_IMAGE_VARIANT" = "lite" ]; then \
         uv sync --frozen --no-install-project --no-dev --extra browser; \
       else \
         uv sync --frozen --no-install-project --no-dev \
           --extra browser --extra desktop --extra local-embedding --extra knowledge-ocr; \
       fi \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/app/.venv/bin:$PATH" \
    PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright

COPY src/ ./src/
COPY --from=frontend-builder /build/src/octop/dashboard/ ./src/octop/dashboard/

COPY .env.example ./
COPY deploy/docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY deploy/docker/bake-desktop.sh /usr/local/bin/bake-desktop.sh
COPY deploy/docker/patches/ ./deploy/docker/patches/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh /usr/local/bin/bake-desktop.sh

# pynput 在 import 时会连接 X。full 的无头构建只确认包已安装，不加载后端。
ARG OCTOP_IMAGE_VARIANT=full
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$PIP_INDEX_URL" ]; then \
        export UV_INDEX_URL="$PIP_INDEX_URL"; \
        if [ -n "$PIP_TRUSTED_HOST" ]; then export UV_INSECURE_HOST="$PIP_TRUSTED_HOST"; fi; \
    fi \
    && if [ "$OCTOP_IMAGE_VARIANT" = "lite" ]; then \
         uv sync --frozen --no-dev --extra browser \
         && .venv/bin/python -c "import octop"; \
       else \
         uv sync --frozen --no-dev \
           --extra browser --extra desktop --extra local-embedding --extra knowledge-ocr \
         && .venv/bin/python -c "import cv2, fastembed, huggingface_hub, mss, rapidocr, onnxruntime, pymupdf; import importlib.util; assert importlib.util.find_spec('pynput')" \
         && apt-get update && apt-get install -y --no-install-recommends fonts-noto-cjk; \
       fi \
    && .venv/bin/python -c "import cubesandbox; from octop_harness.backends.cube_sandbox import CubeSandbox" \
    && if dpkg -s build-essential >/dev/null 2>&1; then \
         # 依赖层已卸掉编译器。lite 没有 apt 列表，未安装就跳过。
         apt-get purge -y --auto-remove build-essential; \
       fi \
    && rm -rf /var/lib/apt/lists/* /tmp/*

# 本地补丁：给 octop-browser / octop-harness 增加 browser_use 的 upload action
# （CDP DOM.setFileInputFiles，绕开 file:// / 混合内容 / base64 注入）。补丁打在
# uv.lock 锁定的依赖版本上；升级 octop-browser/octop-harness 时需重新核对补丁。
# analyze-image-harness：把 analyze_image 列入常驻工具，并把图片 offload 占位符
# 的指引从 read_file 改成 analyze_image（二进制守卫会拦 read_file 读图）。
# acp-model-harness：托管专家按用户选择给 ACP 会话发 session/set_config_option。
# acp-image-harness：托管专家把用户图片作为 ACP image 块转发（路径引用按需读成
# base64，mime/大小白名单，后端 promptCapabilities.image 不支持时退回纯文本）。
# acp-system-prompt-harness：托管专家把 Octop 的会话级规则作为 ACP system_prompt
# 在建会话时下发，runner 不接受该字段时自动退回不带。用户消息不再追加注记。
RUN SP="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && patch -p1 -d "$SP" < ./deploy/docker/patches/browser-upload.patch \
    && patch -p1 -d "$SP" < ./deploy/docker/patches/analyze-image-harness.patch \
    && patch -p1 -d "$SP" < ./deploy/docker/patches/acp-model-harness.patch \
    && patch -p1 -d "$SP" < ./deploy/docker/patches/acp-image-harness.patch \
    && patch -p1 -d "$SP" < ./deploy/docker/patches/acp-system-prompt-harness.patch \
    && .venv/bin/python -c "from octop_browser.tool_interface import _KNOWN_ACTIONS; assert 'set_input_files' in _KNOWN_ACTIONS" \
    && .venv/bin/python -c "from octop_harness.middleware.decision import _TOOLS_ALWAYS_KEPT; assert 'analyze_image' in _TOOLS_ALWAYS_KEPT" \
    && .venv/bin/python -c "from octop_harness.acp.service import ACPService, set_thread_title; assert hasattr(ACPService, '_apply_model_option') and hasattr(ACPService, '_apply_title')" \
    && .venv/bin/python -c "from acp.schema import ImageContentBlock; from octop_harness.acp.managed import _user_prompt_blocks; from octop_harness.acp.service import ACPService; out = ACPService._prompt_blocks_to_models([{'type': 'image', 'data': 'AA==', 'mime_type': 'image/png'}]); assert isinstance(out[0], ImageContentBlock) and callable(_user_prompt_blocks)" \
    && .venv/bin/python -c "import inspect; from octop_harness.acp.managed import managed_system_prompt; from octop_harness.acp.session_index import resume_or_create_session; assert 'system_prompt' in inspect.signature(resume_or_create_session).parameters and callable(managed_system_prompt)"

# full 只装桌面包，不启动 Xvnc。lite 写明未捆绑桌面和浏览器。
ARG OCTOP_IMAGE_VARIANT=full
RUN if [ "$OCTOP_IMAGE_VARIANT" = "lite" ]; then \
      mkdir -p /etc/octop \
      && printf '%s\n' '{"desktop": false, "browser": false, "laya": false}' \
        > /etc/octop/bundled-components.json; \
    else \
      bash /usr/local/bin/bake-desktop.sh; \
    fi

RUN mkdir -p /data/.octop

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD ["sh", "-c", "curl -f http://localhost:${OCTOP_PORT:-8088}/api/health || exit 1"]

ENTRYPOINT ["docker-entrypoint.sh"]
CMD []
