export ATLAS_REVIEW_PATH=$AM_LOCAL/review
mkdir -p "$ATLAS_REVIEW_PATH"
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; exec python -u -m tools.tasksmith_reviewer ) >"$ATLAS_REVIEW_PATH/server.log" 2>&1 &
judge=$!
trap 'kill "$judge" 2>/dev/null || true' EXIT
for i in {1..420}; do
  if ! kill -0 "$judge" 2>/dev/null; then grep -E 'Error|failed|not found|RuntimeError|GLIBC|FATAL|version' "$ATLAS_REVIEW_PATH/server.log" |tail -4|sed -E "s#https?://[^ ]+#URL#g" |cut -c1-155;exit 1;fi
  if test -s "$ATLAS_REVIEW_PATH/port" && curl -fsS "http://127.0.0.1:$(cat "$ATLAS_REVIEW_PATH/port")/health" 2>/dev/null |grep -q '"ok"'; then break;fi
  sleep 2
done
curl -fsS "http://127.0.0.1:$(cat "$ATLAS_REVIEW_PATH/port")/health" | grep -q '"ok"'
echo "Verified CPU reviewer ready"
