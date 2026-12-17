FROM python:3.12-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends tmux && rm -rf /var/lib/apt/lists/*
ENV CI=1 npm_config_yes=true NPM_CONFIG_BEFORE=2026-12-15
WORKDIR /app
COPY before/ /app/
RUN mkdir -p /app && cd /app && bash -lc 'pip install --quiet --disable-pip-version-check --root-user-action=ignore pytest==8.4.2'
COPY before/ /app/
RUN [ -x /usr/local/bin/python3 ] || [ -x /usr/bin/python3 ] || \
    (apt-get update && apt-get install -y --no-install-recommends python3 \
     && rm -rf /var/lib/apt/lists/*) || \
    apk add --no-cache python3 || true
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /workspace && cp -a /app/. /workspace/ && rm -rf /app && ln -s /workspace /app
WORKDIR /workspace
RUN find . -name .git -prune -exec rm -rf {} + && git init -q && printf '.venv/\nvenv/\nnode_modules/\n__pycache__/\n' > .git/info/exclude && git add -A && git -c user.name=Task -c user.email=task@example.invalid commit -qm base --allow-empty
# The separate verifier rebuilds /workspace from this copy plus the
# agent's source diff, so the agent's environment never reaches grading.
RUN mkdir -p /opt/r2e && cp -a /workspace /opt/r2e/pristine && chmod 700 /opt/r2e
WORKDIR /app
