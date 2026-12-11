#!/usr/bin/env bash
# Run the real-time speech-to-speech project.
#
#   ./run.sh            production: build the React app if needed, serve everything on http://localhost:8765
#   ./run.sh dev        development: backend + Vite hot-reload on http://localhost:5173
#   ./run.sh cli [...]  terminal client (s2s.py), extra args are passed through
#   ./run.sh setup      only install/update dependencies and models
#
# Environment overrides:
#   PORT=8765  HOST=127.0.0.1  NO_OPEN=1 (don't open the browser)
#   S2S_LLM=qwen3.5:4b  S2S_WHISPER=...  S2S_TTS=...  S2S_LANGUAGE=en  OLLAMA_HOST=...
set -euo pipefail

cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

MODE="${1:-prod}"
[ $# -gt 0 ] && shift
PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"
export S2S_LLM="${S2S_LLM:-qwen3.5:4b}"
OLLAMA_URL="${OLLAMA_HOST:-http://127.0.0.1:11434}"
[[ "$OLLAMA_URL" == http* ]] || OLLAMA_URL="http://$OLLAMA_URL"
VENV=.venv

log() { printf '\033[1;35m[run]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[run] %s\033[0m\n' "$*" >&2; exit 1; }

setup_python() {
  if [ ! -x "$VENV/bin/python" ]; then
    command -v uv >/dev/null || die "uv not found: install it from https://docs.astral.sh/uv/"
    log "Creating Python 3.11 virtualenv..."
    uv venv -q -p 3.11 "$VENV"
  fi
  # Reinstall only when requirements.txt changed.
  if [ ! -f "$VENV/.req-stamp" ] || [ requirements.txt -nt "$VENV/.req-stamp" ]; then
    log "Installing Python dependencies..."
    uv pip install -q -p "$VENV" -r requirements.txt
    touch "$VENV/.req-stamp"
  fi
}

setup_web() {
  command -v npm >/dev/null || die "npm not found: install Node.js 20+ (https://nodejs.org)"
  if [ ! -d web/node_modules ] || [ web/package.json -nt web/node_modules ]; then
    log "Installing web dependencies..."
    (cd web && npm install --no-audit --no-fund --silent)
    touch web/node_modules
  fi
}

build_web() {
  if [ ! -f web/dist/index.html ] ||
     [ -n "$(find web/src web/public web/index.html web/vite.config.ts -newer web/dist/index.html 2>/dev/null | head -1)" ]; then
    log "Building React app..."
    (cd web && npm run build --silent >/dev/null)
  fi
}

ensure_ollama() {
  command -v ollama >/dev/null || die "ollama not found: install it from https://ollama.com"
  if ! curl -sf -m 2 "$OLLAMA_URL/api/version" >/dev/null; then
    log "Starting Ollama..."
    if [ -d /Applications/Ollama.app ]; then open -ga Ollama; else (ollama serve >/tmp/ollama.log 2>&1 &); fi
    for _ in $(seq 1 30); do curl -sf -m 2 "$OLLAMA_URL/api/version" >/dev/null && break; sleep 1; done
    curl -sf -m 2 "$OLLAMA_URL/api/version" >/dev/null || die "Ollama did not start at $OLLAMA_URL"
  fi
  if ! ollama show "$S2S_LLM" >/dev/null 2>&1; then
    log "Pulling $S2S_LLM..."
    ollama pull "$S2S_LLM"
  fi
}

ensure_port_free() {
  local pid
  pid=$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -1 || true)
  [ -z "$pid" ] || die "Port $1 is already in use by PID $pid ($(ps -p "$pid" -o comm= | xargs basename)). Stop it or use PORT=<other> ./run.sh"
}

open_when_ready() {
  [ "${NO_OPEN:-0}" = 1 ] && return
  (
    for _ in $(seq 1 300); do
      if curl -sf -m 2 "http://$HOST:$PORT/api/health" >/dev/null; then open "$1" 2>/dev/null || true; exit; fi
      sleep 1
    done
  ) &
}

start_backend() {
  log "Starting backend on http://$HOST:$PORT (loading models can take 10-60 s)..."
  # exec so the PID we track (and signal) is uvicorn itself, not a wrapper subshell.
  exec "$VENV/bin/uvicorn" server:app --host "$HOST" --port "$PORT" "$@"
}

wait_backend() {
  until curl -sf -m 2 "http://$HOST:$PORT/api/health" >/dev/null; do
    kill -0 "$1" 2>/dev/null || die "Backend exited during startup."
    sleep 1
  done
}

case "$MODE" in
  prod | start)
    setup_python; setup_web; build_web; ensure_ollama; ensure_port_free "$PORT"
    open_when_ready "http://localhost:$PORT"
    start_backend
    ;;
  dev)
    setup_python; setup_web; ensure_ollama; ensure_port_free "$PORT"; ensure_port_free 5173
    start_backend &
    BACKEND_PID=$!
    trap 'kill $BACKEND_PID 2>/dev/null; wait $BACKEND_PID 2>/dev/null' EXIT INT TERM
    wait_backend "$BACKEND_PID"
    log "Starting Vite dev server on http://localhost:5173"
    PORT=5173 open_when_ready "http://localhost:5173"
    (cd web && S2S_BACKEND="http://$HOST:$PORT" npx vite --port 5173 --strictPort)
    ;;
  cli)
    setup_python; ensure_ollama
    exec "$VENV/bin/python" s2s.py --llm "$S2S_LLM" "$@"
    ;;
  setup)
    setup_python; setup_web; build_web; ensure_ollama
    log "Setup complete."
    ;;
  -h | --help | help)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *)
    die "Unknown mode '$MODE'. Use: prod | dev | cli | setup | help"
    ;;
esac
