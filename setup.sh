#!/bin/bash
set -e

echo "==========================================="
echo "Assets download script"
echo "==========================================="

# ベースディレクトリの作成
BASE_DIR="public/piper"
mkdir -p $BASE_DIR/dist
mkdir -p $BASE_DIR/models
mkdir -p $BASE_DIR/src
mkdir -p $BASE_DIR/assets

# ---------------------------------------------------------
# 1. ONNX Runtime Web (v1.14.0) の取得
# ※最新版のマルチスレッドバグを回避するための特定の安定バージョン
# ---------------------------------------------------------
echo "[1/4] Downloading ONNX Runtime Web v1.14.0..."
curl -sL "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort.min.js" -o "$BASE_DIR/dist/ort.min.js"
curl -sL "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort-wasm.wasm" -o "$BASE_DIR/dist/ort-wasm.wasm"
curl -sL "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort-wasm-simd.wasm" -o "$BASE_DIR/dist/ort-wasm-simd.wasm"

# ---------------------------------------------------------
# 2. OpenJTalk (WASMビルド) と関連ソースの取得
# ---------------------------------------------------------
PIPER_PLUS_COMMIT="8fb674c8dc000caa26ddf66679db46b42d0f5a26"
echo "[2/4] Downloading OpenJTalk WASM and simple_unified_api (Commit: ${PIPER_PLUS_COMMIT:0:7})..."
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/dist/openjtalk.js" -o "$BASE_DIR/dist/openjtalk.js"
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/dist/openjtalk.wasm" -o "$BASE_DIR/dist/openjtalk.wasm"

# TTS解析API
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/src/simple_unified_api.js" -o "$BASE_DIR/src/simple_unified_api.js"
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/src/simple_english_phonemizer.js" -o "$BASE_DIR/src/simple_english_phonemizer.js"
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/src/openjtalk_wrapper.js" -o "$BASE_DIR/src/openjtalk_wrapper.js"
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/src/japanese_phoneme_extract.js" -o "$BASE_DIR/src/japanese_phoneme_extract.js"
curl -sL "https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/src/custom_dictionary.js" -o "$BASE_DIR/src/custom_dictionary.js"

# ---------------------------------------------------------
# 3. 音声AIモデル (Tsukuyomi-chan 300epoch 安定版) の取得
# ---------------------------------------------------------
TSUKUYOMI_COMMIT="60d45b33aa47428f3562f0309f917b61537d0110"
echo "[3/4] Downloading Tsukuyomi-chan ONNX Model (Commit: ${TSUKUYOMI_COMMIT:0:7})..."
# 63MBの巨大ファイルのため、通信状況により時間がかかります
curl -L "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/${TSUKUYOMI_COMMIT}/tsukuyomi-wavlm-300epoch.onnx" -o "$BASE_DIR/models/tsukuyomi-wavlm-300epoch.onnx"
curl -sL "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/${TSUKUYOMI_COMMIT}/config.json" -o "$BASE_DIR/models/tsukuyomi-config.json"

# ---------------------------------------------------------
# 4. OpenJTalk用 辞書ファイルの取得
# ---------------------------------------------------------
echo "[4/4] Downloading OpenJTalk Native Dictionaries..."
mkdir -p "$BASE_DIR/assets/dict"
mkdir -p "$BASE_DIR/assets/voice"

DICT_URL="https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/assets/dict"
VOICE_URL="https://raw.githubusercontent.com/ayutaz/piper-plus/${PIPER_PLUS_COMMIT}/src/wasm/openjtalk-web/assets/voice"

# 辞書ファイルのダウンロード
for file in COPYING char.bin left-id.def matrix.bin pos-id.def rewrite.def right-id.def sys.dic unk.dic; do
  echo "Downloading $file..."
  curl -sL "$DICT_URL/$file" -o "$BASE_DIR/assets/dict/$file"
done

# htsvoiceファイルのダウンロード
echo "Downloading mei_normal.htsvoice..."
curl -sL "$VOICE_URL/mei_normal.htsvoice" -o "$BASE_DIR/assets/voice/mei_normal.htsvoice"

echo "==========================================="
echo " Done."
echo " Run 'python3 -m http.server 3000' and open browser."
echo "==========================================="
