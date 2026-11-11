#!/usr/bin/env bash
# Export a Navya checkpoint on the GPU box and drop it into the demo site.
#
#   ./build.sh /home/rani_beat/small/s5_e7.nemo navya-5m            # export + int8 + parity on NepTel
#   ./build.sh /home/rani_beat/small/s12b_e3.nemo navya-12m --no-parity
#
# Steps: copy box/*.py to the box -> export ONNX fp32 (system NeMo python, CPU only) -> int8 quantise
# (venv python) -> optional parity/WER on all 78 NepTel clips -> copy back to models/<name>/ ->
# publish model.w8.onnx, model.int8.onnx, model.fp32.onnx, vocab.json, meta.json into site/models/<name>/ and
# rebuild site/models/index.json.
set -euo pipefail

NEMO=${1:?usage: ./build.sh /path/on/box/model.nemo <name> [--no-parity]}
NAME=${2:?usage: ./build.sh /path/on/box/model.nemo <name> [--no-parity]}
PARITY=1
[[ "${3:-}" == "--no-parity" ]] && PARITY=0

HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${NAVYA_HOST:?set NAVYA_HOST=user@gpu-box}
SSH_OPTS=(-i "$HOME/.ssh/id_jarvis_poc" -o IdentitiesOnly=yes -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no -o LogLevel=ERROR -o ConnectTimeout=20)
REMOTE=/home/navya_web
box() { ssh "${SSH_OPTS[@]}" "$HOST" "export HOME=/home CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8; cd $REMOTE && $1"; }

echo "==> copying scripts to box"
ssh "${SSH_OPTS[@]}" "$HOST" "mkdir -p $REMOTE"
scp -q "${SSH_OPTS[@]}" "$HERE"/box/*.py "$HOST:$REMOTE/"
box "test -x venv/bin/python || (python -m venv --system-site-packages venv && ./venv/bin/pip install -q onnxruntime)"

echo "==> exporting $NEMO -> $NAME"
box "rm -rf out/$NAME && python export.py export out/$NAME --nemo '$NEMO' 2>&1 | grep -E 'exported|Error|error' ; test -f out/$NAME/model.fp32.onnx"
box "./venv/bin/python export.py quantize out/$NAME 2>&1 | grep -v pthread_setaffinity"

if [[ $PARITY == 1 ]]; then
  echo "==> parity on NepTel (78 clips, CPU, a few minutes)"
  box "./venv/bin/python parity.py '$NEMO' out/$NAME > out/$NAME/parity.log 2>&1; grep -E \"^(nemo|onnx|web)\" out/$NAME/parity.log"
fi

echo "==> fetching artefacts"
mkdir -p "$HERE/models"
rm -rf "$HERE/models/$NAME"
scp -rq "${SSH_OPTS[@]}" "$HOST:$REMOTE/out/$NAME" "$HERE/models/"
box "rm -f out/$NAME/model.*.onnx"   # keep the box small

echo "==> publishing into site/models/$NAME"
DEST="$HERE/site/models/$NAME"
rm -rf "$DEST" && mkdir -p "$DEST"
cp "$HERE/models/$NAME"/{model.w8.onnx,model.int8.onnx,model.fp32.onnx,vocab.json,meta.json} "$DEST/"
python3 "$HERE/scripts/index_models.py" "$HERE/site/models"

# vendor onnxruntime-web once
if [[ ! -f "$HERE/site/vendor/ort.wasm.min.mjs" ]]; then
  (cd "$HERE" && npm install --silent)
  mkdir -p "$HERE/site/vendor"
  cp "$HERE"/node_modules/onnxruntime-web/dist/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} "$HERE/site/vendor/"
fi

ls -la "$DEST"
echo "done. serve with: python3 $HERE/serve.py   (then open http://localhost:8765)"
