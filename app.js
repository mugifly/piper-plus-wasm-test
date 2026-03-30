/**
 * @file app.js
 * @description ブラウザ上で動作するWASM TTS（テキスト読み上げ）エンジン
 *
 * 処理フロー:
 *   テキスト入力
 *     → OpenJTalk WASM により日本語テキスト → 音素列 + HTSラベル列
 *     → VITSモデル（ONNX）により音素列 → Float32音声波形
 *     → Web Audio API により波形 → スピーカー再生
 *
 */

import { SimpleUnifiedPhonemizer } from './public/piper/src/simple_unified_api.js';

// ============================================================
// セクション1: WASM実行環境の設定
// ============================================================
// VITSモデルの推論でWASMのマルチスレッドを使うと波形が崩壊する問題があった。
// シングルスレッドに固定してこの問題を回避する。
// wasmPaths でローカル配置のバイナリを明示指定し、バージョン誤ロードを防ぐ。
ort.env.wasm.wasmPaths = '/public/piper/dist/';
ort.env.wasm.numThreads = 1;

// ============================================================
// セクション2: 音素 → HTSラベルのアライメント同期ユーティリティ
// ============================================================

/**
 * HTSフルラベル文字列から各音素のアクセント情報 [a1, a2, a3] を抽出し、
 * 音素ID配列と1対1で対応するプロソディベクトル配列を返す。
 *
 * @param {string} labelText - OpenJTalkが出力したHTSフルラベル文字列（改行区切り）
 * @returns {number[][]} 各音素に対する [a1_norm, a2_norm, a3_norm] の配列
 */
function buildProsodySequence(labelText) {
    const result = [];
    const labelLines = labelText.split('\n').filter(Boolean);

    for (let lineIdx = 0; lineIdx < labelLines.length; lineIdx++) {
        const currentLine = labelLines[lineIdx];

        // ---- 音素名の抽出: "-音素名+" の形式 ----
        const phonemeMatch = currentLine.match(/\-([^\+]+)\+/);
        if (!phonemeMatch) continue;
        const phonemeName = phonemeMatch[1];

        // ---- sil (無音) の処理 ----
        // 文頭（idx=0）と文末（idx=最後）のみ無音プロソディ [0,0,0] を追加する。
        // 中間のsilは音素配列にも出現しないためスキップする。
        if (phonemeName === 'sil') {
            if (lineIdx === 0 || lineIdx === labelLines.length - 1) {
                result.push([0, 0, 0]);
            }
            continue;
        }

        // ---- pau (ポーズ) の処理 ----
        // 音素配列では '_' として現れるため、無音プロソディを追加する。
        if (phonemeName === 'pau') {
            result.push([0, 0, 0]);
            continue;
        }

        // ---- アクセント値の取り出し: /A:<a1>+<a2>+<a3>/ ----
        const rawA1 = parseInt((currentLine.match(/\/A:([\d\-]+)\+/) || [0, 0])[1]);
        const rawA2 = parseInt((currentLine.match(/\+([\d]+)\+/) || [0, 0])[1]);
        const rawA3 = parseInt((currentLine.match(/\+([\d]+)\//) || [0, 0])[1]);

        // ---- モデルが期待する [0, 10] の範囲に正規化 ----
        // a1 は核からの距離で負値を含むため +5 のオフセットを加える
        const prosodyVector = [
            Math.max(0, Math.min(10, rawA1 + 5)),
            Math.min(10, rawA2),
            Math.min(10, rawA3)
        ];

        // ---- この音素の基本プロソディを追加 ----
        result.push(prosodyVector);

        // ---- アライメント同期: 次行の a2 を先読みして境界記号挿入を検出 ----
        // extractPhonemes() は音素配列に ']', '#', '[' 記号を挿入するが、
        // HTSラベルにはこれらの行が存在しない。
        // 次行の a2 値を先読みして挿入タイミングを判定し、
        // prosodyVector を複製追加することで配列長を一致させる。
        const nextA2 = (() => {
            if (lineIdx >= labelLines.length - 1) return -1;
            const m = labelLines[lineIdx + 1].match(/\+([0-9]+)\+/);
            return m ? parseInt(m[1], 10) : -1;
        })();

        // ']': アクセント核後の下降境界
        if (rawA1 === 0 && nextA2 === rawA2 + 1) result.push(prosodyVector);
        // '#': 語末・アクセント句の境界
        if (rawA2 === rawA3 && nextA2 === 1) result.push(prosodyVector);
        // '[': 新しいアクセント句の開始
        if (rawA2 === 1 && nextA2 === 2) result.push(prosodyVector);
    }

    return result;
}

// ============================================================
// セクション3: 音素文字列 → 整数ID列 変換ユーティリティ
// ============================================================

/**
 * 音素文字の配列を、モデルが受け取る整数IDの配列に変換する。
 *
 * @param {string[]} phonemes - 音素文字配列（例: ["^", "k", "o", "$"]）
 * @param {Object} phonemeIdMap - config.phoneme_id_map（音素→ID配列のマップ）
 * @param {number[]} fallbackIds - 未知音素のフォールバックID（通常 [0]）
 * @returns {number[]} 整数IDのフラット配列
 */
function phonemesToIntIds(phonemes, phonemeIdMap, fallbackIds) {
    const idList = [];
    for (const ph of phonemes) {
        const ids = phonemeIdMap[ph] ?? fallbackIds;
        idList.push(...ids);
    }
    return idList;
}

// ============================================================
// セクション4: プロソディ配列 → ONNX テンソル用 BigInt64Array 変換
// ============================================================

/**
 * [[a1,a2,a3], ...] の2次元配列をフラットなBigInt64Arrayに変換する。
 *
 * @param {number[][]} prosodyList - プロソディベクトルの配列
 * @param {number} targetLength - 音素ID数（不足分はゼロ埋め）
 * @returns {BigInt64Array} [1, N, 3] テンソル用フラット配列
 */
function flattenProsodyToBigInt(prosodyList, targetLength) {
    // 音素ID数と長さが合わない場合はゼロ埋めで補完する
    const padded = [...prosodyList];
    while (padded.length < targetLength) padded.push([0, 0, 0]);

    const flat = new BigInt64Array(targetLength * 3);
    for (let i = 0; i < targetLength; i++) {
        flat[i * 3] = BigInt(padded[i][0]);
        flat[i * 3 + 1] = BigInt(padded[i][1]);
        flat[i * 3 + 2] = BigInt(padded[i][2]);
    }
    return flat;
}

// ============================================================
// セクション5: 音声波形の正規化ユーティリティ
// ============================================================

/**
 * Float32Array の最大絶対振幅が 1.0 を超える場合、
 * 全サンプルを最大振幅で割り込んで正規化する。
 * Web Audio API へ 1.0 超の値を渡すとハードクリッピングが発生するため必須。
 *
 * @param {Float32Array} samples - モデル出力の音声サンプル列（in-place で変更）
 */
function normalizeAmplitude(samples) {
    let peak = 0;
    for (let i = 0; i < samples.length; i++) {
        const absVal = Math.abs(samples[i]);
        if (absVal > peak) peak = absVal;
    }
    if (peak > 1.0) {
        for (let i = 0; i < samples.length; i++) samples[i] /= peak;
    }
}

// ============================================================
// セクション6: TTSパイプラインクラス
// ============================================================

class TTSPipeline {
    constructor() {
        this._phonemizer = null;
        this._session = null;
        this._config = null;
        this._audioCtx = null;
        this._initPromise = null; // 同時呼び出し時の二重初期化防止用
    }

    // ----------------------------------------------------------
    // warmUpAudioContext() - ユーザージェスチャーの同期コード内で呼ぶ
    // iOSでは AudioContext をジェスチャーハンドラーの同期部分で
    // 作成・resume しないと suspended のまま音が鳴らない
    // ----------------------------------------------------------
    warmUpAudioContext() {
        if (!this._audioCtx) {
            this._audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        // suspended 状態を解除（結果を await しないことが重要）
        if (this._audioCtx.state === 'suspended') {
            this._audioCtx.resume();
        }
    }

    // ----------------------------------------------------------
    // initialize() - 遅延初期化（最初の synthesize 呼び出し時に実行）
    // ----------------------------------------------------------
    async initialize() {
        // 既に初期化済みであれば何もしない
        if (this._session) return;

        // 同時に複数回 initialize() が呼ばれた場合、最初の Promise を共有して待つ
        if (this._initPromise) return this._initPromise;
        this._initPromise = this._doInitialize();
        return this._initPromise;
    }

    async _doInitialize() {
        // キャッシュバスターを使わず、ブラウザキャッシュを有効にする
        // （以前の ?v=Date.now() は毎回フルダウンロードを引き起こしていた）
        const ts = '';

        // [1] モデル設定ファイルの読み込み
        // audio.sample_rate / phoneme_id_map / inference パラメータ等を取得する
        const req = await fetch(`/public/piper/models/tsukuyomi-config.json${ts}`);
        this._config = await req.json();

        // [2] OpenJTalk音素解析エンジンの初期化
        // テキスト→音素列・HTSラベル列 の変換に使用する
        this._phonemizer = new SimpleUnifiedPhonemizer();
        await this._phonemizer.initialize({
            openjtalk: {
                jsPath: `/public/piper/dist/openjtalk.js${ts}`,
                wasmPath: `/public/piper/dist/openjtalk.wasm${ts}`,
                dictPath: '/public/piper/assets/dict',
                voicePath: '/public/piper/assets/voice/mei_normal.htsvoice'
            }
        });

        // [3] VITSモデル（ONNX）の推論セッション生成
        // 入力: 音素ID列 + scales + (プロソディ特徴量)
        // 出力: Float32 の音声波形サンプル列
        this._session = await ort.InferenceSession.create(
            `/public/piper/models/tsukuyomi-wavlm-300epoch.onnx${ts}`,
            { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }
        );

        // [4] AudioContextのサンプルレート設定
        // warmUpAudioContext() で既に作成済みの場合はデフォルトレートのまま使用する。
        // iOS では AudioContext をユーザージェスチャー外で作成すると suspended になるため、
        // warmUpAudioContext() で事前に作成しておく設計としている。
        if (!this._audioCtx) {
            this._audioCtx = new (window.AudioContext || window.webkitAudioContext)({
                sampleRate: this._config.audio.sample_rate
            });
        }
    }

    // ----------------------------------------------------------
    // synthesize(text) - テキストから音声波形を生成して返す
    // ----------------------------------------------------------
    async synthesize(text) {
        await this.initialize();

        // [1] テキスト → 音素列 + HTSラベル列
        const labelText = await this._phonemizer.textToPhonemes(text, 'ja');
        const phonemes = this._phonemizer.extractPhonemes(labelText, 'ja');

        // [2] 音素文字 → 整数ID列
        const fallback = this._config.phoneme_id_map['_'] || [0];
        const phonemeIds = phonemesToIntIds(phonemes, this._config.phoneme_id_map, fallback);

        // [3] ONNX テンソルの組み立て
        const feeds = {
            input: new ort.Tensor(
                'int64',
                new BigInt64Array(phonemeIds.map(BigInt)),
                [1, phonemeIds.length]
            ),
            input_lengths: new ort.Tensor(
                'int64',
                new BigInt64Array([BigInt(phonemeIds.length)]),
                [1]
            ),
            scales: new ort.Tensor(
                'float32',
                new Float32Array([
                    this._config.inference.noise_scale || 0.667,
                    this._config.inference.length_scale || 1.0,
                    this._config.inference.noise_w || 0.8
                ]),
                [3]
            )
        };

        // [3a] プロソディ特徴量テンソルの組み立て（モデルが対応している場合のみ）
        if (this._config.prosody_id_map) {
            const prosodySeq = buildProsodySequence(labelText);
            const flatProsody = flattenProsodyToBigInt(prosodySeq, phonemeIds.length);
            feeds['prosody_features'] = new ort.Tensor(
                'int64',
                flatProsody,
                [1, phonemeIds.length, 3]
            );
        }

        // [4] 推論実行
        const outputMap = await this._session.run(feeds);
        const audioTensor = outputMap['output'] || Object.values(outputMap)[0];
        const waveform = new Float32Array(audioTensor.data);

        // [5] 振幅の自動正規化（音割れ防止）
        normalizeAmplitude(waveform);

        return {
            waveform,
            sampleRate: this._config.audio.sample_rate
        };
    }

    // ----------------------------------------------------------
    // play(waveform, sampleRate) - 波形をWeb Audio APIで再生する
    // ----------------------------------------------------------
    async play(waveform, sampleRate) {
        // ブラウザの自動再生ポリシーによるサスペンドを解除する
        if (this._audioCtx.state === 'suspended') {
            await this._audioCtx.resume();
        }

        // Float32 波形データを AudioBuffer に書き込む
        const audioBuffer = this._audioCtx.createBuffer(1, waveform.length, sampleRate);
        audioBuffer.getChannelData(0).set(waveform);

        // ソースノードを生成して再生を開始する
        const sourceNode = this._audioCtx.createBufferSource();
        sourceNode.buffer = audioBuffer;
        sourceNode.connect(this._audioCtx.destination);
        sourceNode.start();

        // 再生完了をPromiseで返す
        return new Promise(resolve => { sourceNode.onended = resolve; });
    }

    // ----------------------------------------------------------
    // speakText(text) - テキスト合成から再生まで一括実行する
    // ----------------------------------------------------------
    async speakText(text) {
        const { waveform, sampleRate } = await this.synthesize(text);
        await this.play(waveform, sampleRate);
    }
}

// ============================================================
// セクション7: UI 制御ロジック
// ============================================================

// TTSパイプラインのシングルトンインスタンスを生成する
const pipeline = new TTSPipeline();

document.addEventListener('DOMContentLoaded', () => {
    const playButton = document.getElementById('play-btn');
    const textInput = document.getElementById('text-input');

    // ステータス表示要素は未使用のため非表示にする
    document.getElementById('status').style.display = 'none';

    // ページ読み込み直後からバックグラウンドで初期化を開始する
    // ユーザーがボタンをクリックするまでの間にモデル・辞書の読み込みを済ませる
    playButton.disabled = true;
    playButton.textContent = '読み込み中...';
    pipeline.initialize()
        .then(() => {
            // 初期化完了後にボタンを有効化する
            playButton.innerHTML = `
                <svg viewBox="0 0 24 24" class="icon"><path fill="currentColor" d="M8 5v14l11-7z"/></svg>
                再生
            `;
            playButton.disabled = false;
            console.log('[TTS] バックグラウンド初期化完了。ボタンが有効化されました。');
        })
        .catch(err => {
            console.error('[TTS] バックグラウンド初期化エラー:', err);
            playButton.textContent = '初期化失敗';
        });

    playButton.addEventListener('click', async () => {
        // テキストが空の場合はデモ文章を使用する
        const inputText = textInput.value.trim()
            || 'こんにちは。これはミニマムに構築された、音声合成の実証コードです。';

        // 処理中は再クリックを防止し、ボタンラベルを変更する
        playButton.disabled = true;
        const labelBeforeClick = playButton.innerHTML;
        playButton.textContent = '合成中...';

        // iOS Safari 対応: ユーザージェスチャーの同期コード内で AudioContext を
        // 作成・resume しておく（await より前に呼ぶことが必須）
        pipeline.warmUpAudioContext();

        try {
            await pipeline.speakText(inputText);
        } catch (err) {
            console.error('[TTS] 合成または再生中にエラーが発生しました:', err);
            alert('エラーが発生しました: ' + err.message);
        } finally {
            // 完了後に元のラベルとクリック可能状態を復元する
            playButton.innerHTML = labelBeforeClick;
            playButton.disabled = false;
        }
    });
});
