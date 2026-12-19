// ============================================================================
// SUBSTANTIALLY ── カメラ・パス化
// 見た目の基準：reference/ の参考画像（Illustrator で作った人のパス）
//
// カメラ映像
//   ① 人物＋持ち物の切り抜き（MediaPipe: selfie_multiclass / Pose Landmarker）
//   ② マスク整形（しきい値・オープニング/クロージング・前フレームとのブレンド）
//   ③ 輪郭抽出（OpenCV findContours RETR_CCOMP ＝ 外側の輪郭＋内側の穴）
//   ④ 直線化（approxPolyDP ＝ 直線だけの多角形。角は丸めない）
//   ⑤ 小さな輪郭の除去
//   ⑤' 内側の線（髪・顔・手・持ち物の部位の境目＋人物の内側のエッジ）
//   ⑥ 輪郭・線ごとに独立したパスとして描画（一筆書きにしない）
// ============================================================================

const TV_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL_URLS = {
    multiclass: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
    pose_lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
    pose_full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
    pose_heavy: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task',
    face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task',
};

// ----------------------------------------------------------------------------
// Parameters（調整パネルの値。localStorage に保存され、次回起動時に復元）
// ----------------------------------------------------------------------------

const DEFAULTS = {
    // ① 切り抜き
    segMode: 'hybrid',     // 'hybrid' | 'person' | 'merged'
    poseModel: 'lite',     // 'lite' | 'full' | 'heavy'
    maxPeople: 4,
    procWidth: 480,        // 処理解像度（横幅 px）
    threshold: 0.5,        // 人物とみなす確率の境目
    // ② マスク整形・ちらつき
    openSize: 2,           // ノイズ除去（オープニング）の大きさ
    closeSize: 7,          // すき間埋め（クロージング）。大きすぎると形がなめらかになりすぎる
    smoothing: 0.4,        // 前フレームとのブレンド率（0 = ブレンドなし）
    shapeFps: 30,
    alternate: true,
    lineSteady: 0.6,       // 前のフレームと同じ線を、前の位置となじませる割合（ちらつき防止）
    lineBirth: 3,          // 新しく出てきた線は、このフレーム数続いてから描く（一瞬だけの線を出さない）
    lineHoldMs: 300,       // 見えなくなった線を、この時間は描き続ける（点滅を防ぐ）
    snapPct: 1.5,          // 角の位置が前のフレームからこれ以内（人の大きさの %）しか動いていなければ、前の位置に寄せる
    snapBlend: 0.6,        // 寄せる強さ
    stillPct: 40,          // 前のフレームからの動きが線の太さのこの % 未満なら、まったく動かさない（静止しているものを静止させる）
    exhibitReloadH: 6,     // 展示モードで、何時間ごとにページを読み込み直すか（0 = しない）       // 骨格と顔の検出を1フレームおきに交互に行い、1フレームの処理を軽くする（動きが滑らかになる）          // パスの形を更新する頻度の上限（処理が間に合う限り毎フレーム）
    // ③ 外側の輪郭
    outerEpsPct: 0.9,      // 直線化の強さ（人物の高さに対する %）
    minArea: 0.3,          // 描かない輪郭の大きさ（画面面積に対する %）
    showHoles: true,       // 内側の穴（中抜き）
    minHoleArea: 0.05,     // 穴の最小面積（%）
    // ④ 内側の線
    showParts: true,       // 部位の境目（髪・顔・手・持ち物の多角形）
    showEdges: true,       // 人物の内側のエッジ（服の境目・靴など）
    innerMax: 20,          // 1人あたりの内側の線の上限
    faceFeatures: true,    // 目・眉・鼻・口（Face Landmarker）
    faceShadow: 1.1,       // 陰影とみなす暗さ（顔の平均から標準偏差の何倍暗いか）
    faceLocal: 7,          // 局所的な陰影とみなす暗さ（まわりより何段暗いか。小さいほど細かく拾う）
    faceAbsPct: 7,         // 顔の線の直線化（顔の大きさに対する %）。参考画像の顔は短い直線が数本だけ
    faceMax: 5,            // 頭（髪＋顔）の中の線の上限
    eyeLineRatio: 1.4,
    faceZoneK: 0.7,        // 目・鼻・口の辺りで、まわりより暗いとみなす度合い（辺りの平均から標準偏差の何倍暗いか）
    faceSteady: 0.5,       // 目・鼻・口の線を前のフレームとなじませる割合（0 = なじませない）     // 顔の中で、長さが幅のこの倍以上の暗い形は1本の直線で表す（0 で囲む）
    innerEpsPct: 1.6,      // 内側の線の直線化（人物の高さに対する %）
    linePts: 3,            // 内側の線1本あたりの点の数の上限（2 = 1本の直線、3 = 1回だけ折れる）
    straightMin: 0.65,     // ジグザグの線を捨てる度合い（両端の距離 ÷ 線の長さ がこれより小さい線は描かない）
    edgeMinLenPct: 9,      // これより短いエッジは捨てる（人物の高さに対する %）
    edgeLow: 40,           // Canny のしきい値
    edgeHigh: 110,
    edgeInsetPct: 3.5,       // 外側の輪郭からどれだけ内側でエッジを取るか（%）
    // ⑤ 見た目（参考画像20枚の実測：線の太さ＝画面の高さの約1.35%で一定、人物は高さの約83%）
    //   背景は白・線は黒で固定。1人＝1本の線。
    lineWidthPct: 1.56,    // 線の太さ（全身が映る距離での人物の高さに対する %。距離によらず一定）。
                           // 参考画像 50 枚の実測：線の太さ ÷ 人物の高さ（頭〜足）= 1.40〜1.64%、中央値 1.56%
    maxLinePct: 5,         // 線の太さの上限（画面の高さに対する %）
    refBodyPct: 83,        // 全身が映る距離での人物の高さ（画面の高さに対する %）。線の太さは、この大きさの人に合わせて一定にする
                           // （前後の位置・近づく／離れるで太さは変えない。参考画像の人物は高さの約83%）
    farAbstract: 0.2,      // 離れるほど抽象的にする強さ（0 = 離れても全身が映る距離と同じ抽象度）
    nearDetail: 0.7,       // 近づくほど細かく、離れるほど抽象的にする強さ（0 = 距離によらず同じ抽象度、1 = 画面上の細かさが一定）
    abstraction: 1,        // 抽象度（直線化の強さ・まとめる線分の長さにかける倍率）
    minSegPct: 1.1,        // これより短い線分はまとめて、長い直線だけにする（その人の高さに対する %）
    spikeAngle: 2,         // これより鈍い角でトンガリ（miter の針）が出る（ほぼすべての鋭角で針を出し、長さは spikeMax で抑える）
    spikeMax: 2,           // トンガリ（針）の長さの上限（線の太さの何倍か）
    strokeTip: 24,         // 内側の線の端を、この角度（°）の細い針にして終える（参考画像の線の端は鋭くとがる。0 = 平らな端）
    tipKeep: 35,           // 輪郭のこの角度（°）より鋭くとがった所（指先・髪の毛先・靴の先・襟）は、直線化しても残す
    mergeAngle: 6,         // これより小さい折れは1本の直線にまとめる（°）
    mirror: true,
    // ⑦ パネル（会場に置いた、黒い線で描かれた板）
    panels: true,          // パネルの線も描く（人が前を通ると、パネルは人の後ろに隠れて重なって見える）
    panelMinPct: 10,       // これより小さい線のかたまりはパネルとみなさない（映像の高さに対する %）
    panelDark: 0.62,       // まわりの明るさの何倍より暗ければパネルの線とみなすか（小さいほど、はっきり黒い線だけ）
    panelLook: 0.85,       // 人の候補のうち、この割合以上が「白い板か細い黒線」ならパネルの絵とみなし、人として描かない
    panelThin: 0.12,       // 線の太さがかたまりの大きさのこの割合より太いもの（塗りつぶした面）は描かない
    panelEpsPct: 0.7,      // パネルの線を直線にまとめる強さ（映像の高さに対する %）
    zoom: 1.0,
    fit: 'contain',        // 'contain' = カメラの映像を切らずに全部表示（背景が白なので余白は見えない）、'cover' = 画面いっぱいに広げる（上下や左右が切れる）
    // ⑥ 参考画像の重ね表示
    refShow: false,
    refIndex: 21,
    refOpacity: 0.35,
};
const PARAMS_KEY = 'substantially.params.v27';

function loadParams() {
    const p = { ...DEFAULTS };
    try {
        const saved = JSON.parse(localStorage.getItem(PARAMS_KEY) || '{}');
        for (const k of Object.keys(DEFAULTS)) {
            if (k in saved && typeof saved[k] === typeof DEFAULTS[k]) p[k] = saved[k];
        }
    } catch (e) { }
    return p;
}
function saveParams() {
    try { localStorage.setItem(PARAMS_KEY, JSON.stringify(params)); } catch (e) { }
}

const params = loadParams();

// プロジェクターの向き（描画のときだけ使う。カメラの座標・検出結果は書き換えない）
//   projector：ON でパスだけ左右反転（今の鏡表示を打ち消す。カメラが来場者の後ろから壁を撮る展示用）
//   flipY：ON でパスだけ上下反転（プロジェクターを天吊り・逆さに置いたとき用）
//   P キー／V キー、または URL の ?projector=1&flipY=0 で切り替え。localStorage に保存し、読み込み直しても残る
const VIEW_KEY = 'substantially.view';
const view = { projector: false, flipY: false };
try {
    const saved = JSON.parse(localStorage.getItem(VIEW_KEY) || '{}');
    if (typeof saved.projector === 'boolean') view.projector = saved.projector;
    if (typeof saved.flipY === 'boolean') view.flipY = saved.flipY;
} catch (e) { }
try {
    const q = new URLSearchParams(location.search);
    const flag = (v) => /^(1|true|on|yes)$/i.test(v);
    if (q.has('projector')) view.projector = flag(q.get('projector'));
    if (q.has('flipY')) view.flipY = flag(q.get('flipY'));
} catch (e) { }
function saveView() {
    try { localStorage.setItem(VIEW_KEY, JSON.stringify(view)); } catch (e) { }
}
saveView();
// パスの x を左右反転して描くか（鏡表示と、それを打ち消すプロジェクターモードの組み合わせ）
function drawMirrorX() { return params.mirror !== view.projector; }
// 正規化座標 [0..1] の点を、描画用の向きに変える（新しい配列を返す。元の座標は変えない）
function viewPoint(p) {
    return [drawMirrorX() ? 1 - p[0] : p[0], view.flipY ? 1 - p[1] : p[1]];
}

// ----------------------------------------------------------------------------
// State
// ----------------------------------------------------------------------------

const state = {
    streaming: false,
    opencvReady: false,
    frozen: false,
    lastVideoTime: -1,
    lastTs: 0,
    vw: 0, vh: 0,          // 最後に処理した映像のサイズ
    renderScale: 1,        // 最後の描画での 映像px → canvas px の倍率
};
const stats = { fps: 0, paths: 0, parts: 0, ink: 0 };

let wakeLock = null; // Wake Lock API for keeping screen awake

// Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { alpha: false });
const startBtn = document.getElementById('startBtn');
const introNote = document.getElementById('introNote');
const statusBadge = document.getElementById('statusBadge');

// 1フレーム分の結果（座標は 0〜1 に正規化）:
// [{ h: 人物の高さ, path: [[x,y],...]（1人分を1本につないだ線）, parts: つないだ要素の数 }]
let figures = [];
// 人ごとの追跡（前フレームとのブレンド用）: { id, mask: Float32Array, anchor: {x,y}|null, missing }
let tracks = [];

// ----------------------------------------------------------------------------
// Status badge
// ----------------------------------------------------------------------------

let badgeTimer = null;
function showBadge(text, ms = 0) {
    if (!statusBadge) return;
    clearTimeout(badgeTimer);
    statusBadge.textContent = text;
    statusBadge.classList.remove('hidden');
    if (ms > 0) badgeTimer = setTimeout(updateBadge, ms);
}
function updateBadge() {
    if (!statusBadge) return;
    if (modelLoading) { statusBadge.textContent = 'LOADING MODEL'; statusBadge.classList.remove('hidden'); }
    else if (rec.mr) { statusBadge.textContent = '● REC ' + recTime(); statusBadge.classList.remove('hidden'); }
    else if (state.frozen) { statusBadge.textContent = 'FREEZE'; statusBadge.classList.remove('hidden'); }
    else statusBadge.classList.add('hidden');
}

// ----------------------------------------------------------------------------
// OpenCV
// ----------------------------------------------------------------------------

function checkDependencies() {
    try {
        if (window.cv && typeof window.cv.Mat === 'function') {
            if (!state.opencvReady) {
                console.log("OpenCV Ready");
                state.opencvReady = true;
                startBtn.disabled = false;
                startBtn.textContent = 'START';
            }
            return;
        }
    } catch (e) {
        console.error("OpenCV Check Error: ", e);
    }
    setTimeout(checkDependencies, 200);
}
checkDependencies();

// 10秒経ってもロードが終わらない場合は画面にお知らせを出す
setTimeout(() => {
    if (!state.opencvReady) {
        if (introNote) introNote.innerHTML = '読み込みが完了しません。インターネット接続を確認し、ローカルサーバーか公開URLで開いてください（file:// では動きません）。';
    }
}, 10000);

let binMat = null, tmpMat = null, edgeMat = null, grayMat = null, insetMat = null; // 処理解像度の作業用画像
const kernelCache = new Map();

function getKernel(size) {
    if (!kernelCache.has(size)) {
        kernelCache.set(size, cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(size, size)));
    }
    return kernelCache.get(size);
}

// ----------------------------------------------------------------------------
// ① MediaPipe models
// ----------------------------------------------------------------------------

let tv = null;              // tasks-vision module
let fileset = null;
let segmenter = null;       // selfie_multiclass（人物＋髪・服・アクセサリー）
let poseLandmarker = null;  // 人ごとのマスク
let poseModelLoaded = null;
let faceLandmarker = null;  // 目・眉・鼻・口
let modelLoading = null;

function needsSegmenter() { return params.segMode !== 'person'; }
function needsPose() { return params.segMode !== 'merged'; }
function modelsReady() {
    if (modelLoading) return false;
    if (needsSegmenter() && !segmenter) return false;
    if (needsPose() && (!poseLandmarker || poseModelLoaded !== params.poseModel)) return false;
    if (params.faceFeatures && !faceLandmarker) return false;
    return true;
}

async function createWithFallback(create, options, gpu = true) {
    if (!gpu) return await create({ ...options, baseOptions: { ...options.baseOptions, delegate: 'CPU' } });
    try {
        return await create({ ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } });
    } catch (e) {
        console.warn('GPU で起動できなかったため CPU で再試行します', e);
        return await create({ ...options, baseOptions: { ...options.baseOptions, delegate: 'CPU' } });
    }
}

async function ensureModels() {
    while (modelLoading) {
        try { await modelLoading; } catch (e) { }
    }
    if (modelsReady()) return;

    modelLoading = (async () => {
        if (!tv) {
            tv = await import(`${TV_URL}/vision_bundle.mjs`);
            fileset = await tv.FilesetResolver.forVisionTasks(`${TV_URL}/wasm`);
        }
        if (needsSegmenter() && !segmenter) {
            segmenter = await createWithFallback(
                (o) => tv.ImageSegmenter.createFromOptions(fileset, o),
                {
                    baseOptions: { modelAssetPath: MODEL_URLS.multiclass },
                    runningMode: 'VIDEO',
                    outputConfidenceMasks: true,
                    outputCategoryMask: true,
                });
        }
        if (needsPose() && (!poseLandmarker || poseModelLoaded !== params.poseModel)) {
            if (poseLandmarker) { poseLandmarker.close(); poseLandmarker = null; }
            const model = params.poseModel;
            poseLandmarker = await createWithFallback(
                (o) => tv.PoseLandmarker.createFromOptions(fileset, o),
                {
                    baseOptions: { modelAssetPath: MODEL_URLS['pose_' + model] },
                    runningMode: 'VIDEO',
                    numPoses: params.maxPeople,
                    outputSegmentationMasks: true,
                    minPoseDetectionConfidence: 0.5,
                    minPosePresenceConfidence: 0.5,
                    minTrackingConfidence: 0.5,
                },
                // GPU だと人物マスクが全て 0 で返ってくる（tasks-vision 0.10.14 で確認）ため CPU で動かす
                false);
            poseModelLoaded = model;
        }
        if (params.faceFeatures && !faceLandmarker) {
            faceLandmarker = await createWithFallback(
                (o) => tv.FaceLandmarker.createFromOptions(fileset, o),
                {
                    baseOptions: { modelAssetPath: MODEL_URLS.face },
                    runningMode: 'IMAGE',  // 頭の部分を切り出した画像ごとに使う
                    numFaces: 1,
                    minFaceDetectionConfidence: 0.4,
                    minFacePresenceConfidence: 0.4,
                    minTrackingConfidence: 0.4,
                });
        }
    })();
    updateBadge();
    try {
        await modelLoading;
    } catch (e) {
        console.error('モデルの読み込みに失敗しました', e);
        showBadge('モデルの読み込みに失敗しました（Console を確認）', 6000);
    } finally {
        modelLoading = null;
        updateBadge();
    }
}

// ----------------------------------------------------------------------------
// ①〜② Masks
// ----------------------------------------------------------------------------

const procCanvas = document.createElement('canvas');
const procCtx = procCanvas.getContext('2d', { willReadFrequently: true });
let procW = 0, procH = 0;
let frameNo = 0, poseCache = null, faceCache = null; // 交互検出用の前の結果

// float マスクを (dw, dh) にバイリニアで拡大縮小（常にコピーを返す）
function resizeFloat(src, sw, sh, dw, dh) {
    if (sw === dw && sh === dh) return new Float32Array(src);
    const out = new Float32Array(dw * dh);
    const fx = sw / dw, fy = sh / dh;
    for (let y = 0; y < dh; y++) {
        const syf = Math.min(sh - 1, Math.max(0, (y + 0.5) * fy - 0.5));
        const y0 = Math.floor(syf), y1 = Math.min(sh - 1, y0 + 1), wy = syf - y0;
        for (let x = 0; x < dw; x++) {
            const sxf = Math.min(sw - 1, Math.max(0, (x + 0.5) * fx - 0.5));
            const x0 = Math.floor(sxf), x1 = Math.min(sw - 1, x0 + 1), wx = sxf - x0;
            const a = src[y0 * sw + x0], b = src[y0 * sw + x1];
            const c = src[y1 * sw + x0], d = src[y1 * sw + x1];
            out[y * dw + x] = (a + (b - a) * wx) * (1 - wy) + (c + (d - c) * wx) * wy;
        }
    }
    return out;
}

// 人の位置（肩と腰の中心）。フレーム間で同じ人を対応づけるのに使う
function anchorOf(landmarks) {
    if (!landmarks || !landmarks.length) return null;
    const ids = [11, 12, 23, 24].filter(i => landmarks[i]);
    const pts = ids.length ? ids.map(i => landmarks[i]) : landmarks;
    let x = 0, y = 0;
    for (const p of pts) { x += p.x; y += p.y; }
    return { x: x / pts.length, y: y / pts.length };
}

// しきい値以上の画素の連結成分ラベリング（4近傍）
function labelComponents(fg, thr, w, h) {
    const n = w * h;
    const map = new Int32Array(n);
    const stack = new Int32Array(n);
    let count = 0;
    for (let s = 0; s < n; s++) {
        if (map[s] || fg[s] < thr) continue;
        count++;
        let sp = 0;
        map[s] = count; stack[sp++] = s;
        while (sp) {
            const i = stack[--sp];
            const x = i % w;
            let j;
            if (x > 0 && !map[j = i - 1] && fg[j] >= thr) { map[j] = count; stack[sp++] = j; }
            if (x < w - 1 && !map[j = i + 1] && fg[j] >= thr) { map[j] = count; stack[sp++] = j; }
            if (i >= w && !map[j = i - w] && fg[j] >= thr) { map[j] = count; stack[sp++] = j; }
            if (i < n - w && !map[j = i + w] && fg[j] >= thr) { map[j] = count; stack[sp++] = j; }
        }
    }
    return { map, count };
}

// 統合マスク（人物＋持ち物）を、人ごとのマスクに振り分ける。
// - Pose のマスクがかかる画素はその人へ（重なる部分は両方の人に入る → 線が交差する）
// - 手に持った傘やバッグなど Pose が拾わない画素は、つながっている人へ
// - どの人ともつながっていない塊は、大きければ別の人として残し、小さければ（背景の誤検出として）捨てる
function composeHybrid(fg, people, w, h) {
    if (!fg) return people;
    if (!people.length) return [{ anchor: null, mask: fg }];
    const n = w * h, K = people.length, thr = params.threshold;
    const ASSIGN = 0.3;
    const { map, count } = labelComponents(fg, thr, w, h);
    const votes = new Float32Array((count + 1) * K);
    const out = people.map(p => ({ anchor: p.anchor, lm: p.lm, mask: new Float32Array(n) }));
    const assigned = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
        const f = fg[i], lab = map[i];
        for (let k = 0; k < K; k++) {
            const c = people[k].mask[i];
            if (c >= ASSIGN) {
                // 前のフレームの骨格マスク（stale）は人の振り分けだけに使い、形は今の切り抜きに従う（残像を出さない）
                out[k].mask[i] = people[k].stale ? f : (f > c ? f : c);
                assigned[i] = 1;
                if (lab) votes[lab * K + k]++;
            }
        }
    }
    // 人ごとの骨格マスクの範囲。持ち物として足すのは、この範囲の少し外側まで（人に触れているソファや机を人にしない）
    const bb = out.map(() => [Infinity, Infinity, -Infinity, -Infinity]);
    for (let i = 0; i < n; i++) {
        const x = i % w, y = (i / w) | 0;
        for (let k = 0; k < K; k++) if (people[k].mask[i] >= ASSIGN) {
            const b = bb[k];
            if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y;
        }
    }
    for (const b of bb) {
        if (!(b[2] >= b[0])) continue;
        const ph = b[3] - b[1];
        b[0] -= ph * 0.18; b[2] += ph * 0.18; b[1] -= ph * 0.08; b[3] += ph * 0.05;
    }
    const owner = new Int32Array(count + 1).fill(-1);
    for (let c = 1; c <= count; c++) {
        let best = 0;
        for (let k = 0; k < K; k++) {
            const v = votes[c * K + k];
            if (v > best) { best = v; owner[c] = k; }
        }
    }
    // Pose が検出できなかった人（遠い・横向き・重なりなど）の塊は、十分大きければ独立した人として残す
    const size = new Int32Array(count + 1), sx = new Float64Array(count + 1), sy = new Float64Array(count + 1);
    for (let i = 0; i < n; i++) {
        const c = map[i];
        if (c && owner[c] < 0) { size[c]++; sx[c] += i % w; sy[c] += (i / w) | 0; }
    }
    const minPx = params.minArea / 100 * n;
    // 骨格のない塊は、髪・顔・肌が少しでも写っているときだけ人として残す（家具などの誤検出を描かない）
    const skin = new Int32Array(count + 1);
    if (classMap && classMap.length === n) {
        for (let i = 0; i < n; i++) {
            const c = map[i], k = classMap[i];
            if (c && owner[c] < 0 && (k === CLS.hair || k === CLS.face || k === CLS.body)) skin[c]++;
        }
    }
    const extra = new Map();
    for (let c = 1; c <= count; c++) {
        if (owner[c] < 0 && size[c] >= minPx && (!classMap || skin[c] >= size[c] * 0.02)) {
            const e = { anchor: { x: sx[c] / size[c] / w, y: sy[c] / size[c] / h }, mask: new Float32Array(n) };
            extra.set(c, e);
            out.push(e);
        }
    }
    for (let i = 0; i < n; i++) {
        if (assigned[i] || !map[i]) continue;
        const o = owner[map[i]];
        if (o >= 0) {
            const b = bb[o], x = i % w, y = (i / w) | 0;
            if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) out[o].mask[i] = fg[i];
        }
        else if (extra.has(map[i])) extra.get(map[i]).mask[i] = fg[i];
    }
    return out;
}

// マスクの重心（0〜1）。人の対応づけに使う（骨格が取れたフレームと取れないフレームで基準が変わらないように）
function centroidOf(mask, w, h) {
    const thr = params.threshold;
    let sx = 0, sy = 0, n = 0;
    for (let y = 0, i = 0; y < h; y += 2, i = y * w) {
        for (let x = 0; x < w; x += 2, i += 2) {
            if (mask[i] >= thr) { sx += x; sy += y; n++; }
        }
    }
    return n ? { x: sx / n / w, y: sy / n / h, n } : null;
}

// 前フレームの人と対応づけて、マスクをブレンド（ちらつき防止）。
// 見失った人の「大きさ」（線の太さ・抽象度の基準）は少しの間覚えておき、近くに現れた人に引き継ぐ
// （骨格や顔が一瞬取れなかっただけで、線の太さや抽象度が変わらないように）
let nextTrackId = 1;
let lostTracks = [];
function updateTracks(frameMasks) {
    const a = params.smoothing;
    const used = new Set();
    const next = [];
    const now = performance.now();
    for (const fm of frameMasks) {
        const c = centroidOf(fm.mask, procW, procH);
        if (!c) continue;
        let best = null, bestD = Infinity;
        for (const t of tracks) {
            if (used.has(t) || t.mask.length !== fm.mask.length || !t.center) continue;
            const d = Math.hypot(c.x - t.center.x, c.y - t.center.y);
            if (d < bestD) { bestD = d; best = t; }
        }
        if (best && bestD <= 0.25) {
            used.add(best);
            const m = best.mask, cur = fm.mask;
            // 変化の小さい画素（静止している所の縁のノイズ）は強くなじませ、大きく変わった画素（動いた所）はすぐ追う
            const aStill = Math.max(a, 0.8);
            for (let i = 0; i < m.length; i++) {
                const k = Math.abs(cur[i] - m[i]) < 0.35 ? aStill : a;
                m[i] = m[i] * k + cur[i] * (1 - k);
            }
            best.anchor = fm.anchor;
            best.lm = fm.lm || null;
            best.center = c;
            best.missing = 0;
            next.push(best);
        } else {
            const t = { id: nextTrackId++, mask: fm.mask, anchor: fm.anchor, lm: fm.lm || null, center: c, missing: 0 };
            // 2 秒以内に見失った近くの人の大きさを引き継ぐ
            let li = -1, ld = 0.3;
            lostTracks.forEach((o, k) => {
                const d = Math.hypot(c.x - o.center.x, c.y - o.center.y);
                if (now - o.at < 2000 && d < ld) { ld = d; li = k; }
            });
            if (li >= 0) {
                const o = lostTracks.splice(li, 1)[0];
                Object.assign(t, { scale: o.scale, hist: o.hist, faceEst: o.faceEst, faceAt: o.faceAt, torsoEst: o.torsoEst, torsoAt: o.torsoAt });
            }
            next.push(t);
        }
    }
    // 見失った人は数フレームかけてフェードアウト
    for (const t of tracks) {
        if (used.has(t)) continue;
        t.missing++;
        if (a > 0 && t.missing <= 6 && t.mask.length === procW * procH) {
            const m = t.mask;
            for (let i = 0; i < m.length; i++) m[i] *= a;
            next.push(t);
        } else if (t.scale && t.center) {
            lostTracks.push({ center: t.center, at: now, scale: t.scale, hist: t.hist, faceEst: t.faceEst, faceAt: t.faceAt, torsoEst: t.torsoEst, torsoAt: t.torsoAt });
        }
    }
    lostTracks = lostTracks.filter(o => now - o.at < 2000).slice(-8);
    tracks = next;
}

// 人の「大きさ」（全身の高さの見積もり。画面の高さ＝1）を安定させる。
// 見積もりは 3 つ：マスクの高さ／顔の大きさ（額〜あご ≒ 身長の 13%）／胴の長さ（肩〜腰 ≒ 身長の 30%）。
// 顔や骨格が一瞬取れなくても 3 秒は前の値を使い、直近 9 回の中央値をとり、
// 4% 未満の変化は無視して、ゆっくり追いかける（線の太さ・抽象度が急に変わらない）
// 線の太さ（映像の高さ＝1 に対する割合）。人の大きさ・前後の位置によらず、全身が映る距離での太さで一定
function lineWidthN() { return params.refBodyPct / 100 * params.lineWidthPct / 100; }
// 近さ（全身が映る距離 = 1、近づくほど大きい）→ 抽象化の基準の大きさにかける倍率。
// 近づくと 1 より小さくなり（細かく描く）、離れると大きくなる（抽象的に描く）
// 離れたときは弱めにする（遠くの人を抽象化しすぎると、人だと分からなくなる）
function detailFactor(near) {
    const n = Math.max(0.2, near);
    return Math.pow(n, n >= 1 ? -params.nearDetail : -params.farAbstract);
}

function updateScale(track, hPxN, faces, full) {
    const now = performance.now();
    let est = hPxN;
    let fEst = 0;
    for (const fc of faces) fEst = Math.max(fEst, fc.faceH / 0.13);
    if (fEst) { track.faceEst = fEst; track.faceAt = now; }
    else if (track.faceEst && now - track.faceAt < 3000) fEst = track.faceEst;
    let tEst = 0;
    const lm = track.lm;
    if (lm && lm[11] && lm[12] && lm[23] && lm[24]) {
        const ax = state.vw && state.vh ? state.vw / state.vh : 16 / 9;
        const vis = (p) => p.visibility === undefined || p.visibility > 0.5;
        if (vis(lm[11]) && vis(lm[12]) && vis(lm[23]) && vis(lm[24])) {
            const sx = (lm[11].x + lm[12].x) / 2, sy = (lm[11].y + lm[12].y) / 2;
            const hx = (lm[23].x + lm[24].x) / 2, hy = (lm[23].y + lm[24].y) / 2;
            tEst = Math.hypot((sx - hx) * ax, sy - hy) / 0.3;
        }
    }
    if (tEst) { track.torsoEst = tEst; track.torsoAt = now; }
    else if (track.torsoEst && now - track.torsoAt < 3000) tEst = track.torsoEst;
    // 全身が画面に収まっているときは、描く人物の高さそのものを基準にする（参考画像と同じ測り方）。
    // 切り抜きが足りないときだけ、顔・胴からの見積もりで補う。はみ出しているときは見積もりの大きいほう
    est = full ? Math.max(est, 0.8 * Math.max(fEst, tEst)) : Math.max(est, fEst, tEst);

    const hist = track.hist || (track.hist = []);
    hist.push(est);
    if (hist.length > 9) hist.shift();
    const med = hist.slice().sort((p, q) => p - q)[hist.length >> 1];
    if (!track.scale) track.scale = med;
    else if (Math.abs(med / track.scale - 1) > 0.04) track.scale += (med - track.scale) * 0.12;
    return track.scale;
}
// ----------------------------------------------------------------------------
// ②〜⑤ Mask → 直線の多角形（外側の輪郭・中抜き・内側の線）
// ----------------------------------------------------------------------------

// selfie_multiclass のクラス
const CLS = { bg: 0, hair: 1, body: 2, face: 3, clothes: 4, others: 5 };
const PART_CLASSES = [CLS.hair, CLS.face, CLS.body, CLS.others]; // 髪・顔・手（肌）・持ち物

let classConf = null;   // クラスごとの確率（時間方向に平滑化）
let classMap = null;    // 画素ごとのクラス
let prevCat = null;     // 前フレームのクラス（ちらつき防止）
let edgesReady = false;

function allocMats(w, h) {
    for (const m of [binMat, tmpMat, edgeMat, grayMat, insetMat]) if (m) m.delete();
    binMat = new cv.Mat(h, w, cv.CV_8UC1);
    insetMat = new cv.Mat(h, w, cv.CV_8UC1);
    tmpMat = new cv.Mat(h, w, cv.CV_8UC1);
    edgeMat = new cv.Mat(h, w, cv.CV_8UC1);
    grayMat = new cv.Mat(h, w, cv.CV_8UC1);
    classConf = null;
    classMap = null;
}

function approxPoly(contour, eps, w, h) {
    const approx = new cv.Mat();
    cv.approxPolyDP(contour, approx, eps, true);
    const n = approx.rows;
    let pts = null;
    if (n >= 3) {
        const d = approx.data32S;
        pts = new Array(n);
        for (let j = 0; j < n; j++) pts[j] = [(d[j * 2] + 0.5) / w, (d[j * 2 + 1] + 0.5) / h];
    }
    approx.delete();
    return pts;
}

// 輪郭を直線化するとき、鋭くとがった所（指先・髪の毛先・靴の先・襟・股や脇の切れ込み）は残す。
// 参考画像では、細かい部位はこの「とがった先」の鋭い針で繊細に表されている。
// まず輪郭の点ごとに、前後 k 点との角度を測って鋭い所を探し、そこを必ず通るように区間ごとに直線化する
function approxKeepTips(contour, eps, w, h, lwPx, fineBox = null) {
    const raw = contourPoints(contour);
    const n = raw.length;
    const inFine = (p) => !!fineBox && p[0] >= fineBox[0] && p[0] <= fineBox[2] && p[1] >= fineBox[1] && p[1] <= fineBox[3];
    if (n < 12 || !(params.tipKeep > 0)) return approxPoly(contour, eps, w, h);
    const k = Math.max(3, Math.round(lwPx * 1.5));
    if (n < k * 4) return approxPoly(contour, eps, w, h);
    const lim = params.tipKeep * Math.PI / 180;
    const ang = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        const p = raw[i], a = raw[(i - k + n) % n], b = raw[(i + k) % n];
        const ux = a[0] - p[0], uy = a[1] - p[1], vx = b[0] - p[0], vy = b[1] - p[1];
        const lu = Math.hypot(ux, uy), lv = Math.hypot(vx, vy);
        ang[i] = lu > 0 && lv > 0 ? Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / (lu * lv)))) : Math.PI;
    }
    const keep = [];
    for (let i = 0; i < n; i++) {
        if (ang[i] >= lim) continue;
        let isMin = true; // 前後 k 点の中でいちばん鋭い点だけ
        for (let j = -k; j <= k && isMin; j++) if (j && ang[(i + j + n) % n] < ang[i]) isMin = false;
        if (!isMin) continue;
        // 小さすぎるとがり（ノイズ）は残さない：先端と前後の点の中点の距離
        const a = raw[(i - k + n) % n], b = raw[(i + k) % n];
        const depth = Math.hypot(raw[i][0] - (a[0] + b[0]) / 2, raw[i][1] - (a[1] + b[1]) / 2);
        if (depth >= lwPx * 1.2) keep.push(i);
    }
    // 頭の範囲の出入り口も区切りにして、その中だけ細かく直線化する
    if (fineBox) for (let i = 0; i < n; i++) if (inFine(raw[i]) !== inFine(raw[(i + n - 1) % n])) keep.push(i);
    keep.sort((a, b) => a - b);
    if (!keep.length) return approxPoly(contour, eps, w, h);
    if (keep.length === 1) keep.push((keep[0] + (n >> 1)) % n);
    const out = [];
    for (let s2 = 0; s2 < keep.length; s2++) {
        const i0 = keep[s2], i1 = keep[(s2 + 1) % keep.length];
        const seg = [];
        for (let j = i0; ; j = (j + 1) % n) { seg.push(raw[j]); if (j === i1) break; if (seg.length > n) break; }
        const sp = simplifyOpen(seg, inFine(seg[seg.length >> 1]) ? eps * 0.45 : eps);
        for (let j = 0; j < sp.length - 1; j++) out.push(sp[j]); // 区間の終わりは次の区間の始まり
    }
    if (out.length < 3) return approxPoly(contour, eps, w, h);
    const pts = out.map(([x, y]) => [(x + 0.5) / w, (y + 0.5) / h]);
    pts.tips = new Set(keep.map(i => (raw[i][0] + 0.5) / w + ',' + (raw[i][1] + 0.5) / h));
    return pts;
}

// 開いた線のダグラス・ポイカー法（直線化）
function simplifyOpen(pts, eps) {
    const n = pts.length;
    if (n <= 2) return pts.slice();
    const keep = new Uint8Array(n);
    keep[0] = keep[n - 1] = 1;
    const stack = [[0, n - 1]];
    const e2 = eps * eps;
    while (stack.length) {
        const [a, b] = stack.pop();
        const [ax, ay] = pts[a], [bx, by] = pts[b];
        const dx = bx - ax, dy = by - ay;
        const L2 = dx * dx + dy * dy || 1;
        let best = -1, bestD = e2;
        for (let i = a + 1; i < b; i++) {
            const t = ((pts[i][0] - ax) * dx + (pts[i][1] - ay) * dy) / L2;
            const px = ax + t * dx - pts[i][0], py = ay + t * dy - pts[i][1];
            const d = px * px + py * py;
            if (d > bestD) { bestD = d; best = i; }
        }
        if (best > 0) { keep[best] = 1; stack.push([a, best], [best, b]); }
    }
    return pts.filter((_, i) => keep[i]);
}

// 内側の線を「シンプルな直線」に整える：ジグザグの線は捨て、点の数を上限まで減らす。
// 点列はピクセル座標（開いた線）。捨てるときは null
function tidyLine(seg, eps, maxPts = params.linePts) {
    if (seg.length < 2) return null;
    let path = 0;
    for (let j = 1; j < seg.length; j++) path += Math.hypot(seg[j][0] - seg[j - 1][0], seg[j][1] - seg[j - 1][1]);
    const a = seg[0], b = seg[seg.length - 1];
    const chord = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (!(path > 0) || chord / path < params.straightMin) return null; // ガタガタ・行き来する線
    let pts = simplifyOpen(seg, eps), e = eps;
    for (let t = 0; pts.length > maxPts && t < 12; t++) { e *= 1.5; pts = simplifyOpen(seg, e); }
    return pts.length >= 2 ? pts : null;
}

// 開いた線の両端を、その向きのまま形の縁（マスクの外に出る所）まで伸ばす。
// 参考画像の内側の線（服の皺・前髪の線）は、宙に浮かずに輪郭まで届いて交わる。
// pts はピクセル座標。maxLen までに縁に届かなければ、その端はそのまま
function extendToEdge(pts, mask, W, H, maxLen) {
    if (pts.length < 2 || !(maxLen > 0)) return pts;
    const out = pts.map(p => p.slice());
    const ext = (end, prev) => {
        const dx = end[0] - prev[0], dy = end[1] - prev[1], L = Math.hypot(dx, dy);
        if (!(L > 0)) return end;
        const ux = dx / L, uy = dy / L;
        for (let t = 1; t <= maxLen; t++) {
            const x = Math.round(end[0] + ux * t), y = Math.round(end[1] + uy * t);
            if (x < 0 || y < 0 || x >= W || y >= H || !mask[y * W + x]) return [end[0] + ux * (t - 1), end[1] + uy * (t - 1)];
        }
        return end;
    };
    out[0] = ext(out[0], out[1]);
    out[out.length - 1] = ext(out[out.length - 1], out[out.length - 2]);
    return out;
}

function contourPoints(c) {
    const d = c.data32S, n = c.rows, pts = new Array(n);
    for (let j = 0; j < n; j++) pts[j] = [d[j * 2], d[j * 2 + 1]];
    return pts;
}

function oddSize(v) {
    const n = Math.round(v);
    return n <= 1 ? 0 : (n % 2 ? n : n + 1);
}

// 髪・顔・肌（手）・持ち物の部位の境目を内側の線にする。
// 外側の輪郭と重なる部分は捨て、人物の内側を通る部分（髪と顔、袖と手、服と持ち物の境目など）だけ残す。
// 全体が内側にある形（顔の中の目・口、服の上のバッグなど）は閉じた多角形のまま残す。
function classParts(w, h, hPx, sPx) {
    const out = [];
    if (!classMap) return out;
    const eps = Math.max(0.5, sPx * params.innerEpsPct * params.abstraction / 100);
    const minA = Math.pow(hPx * 0.015, 2); // 消すのは点状のノイズだけ（細長い形は残す）
    const minLen = hPx * params.edgeMinLenPct / 100;
    const tb = binMat.data, td = tmpMat.data, inside = insetMat.data;
    for (const c of PART_CLASSES) {
        let any = false;
        for (let i = 0; i < td.length; i++) {
            const on = tb[i] && classMap[i] === c;
            td[i] = on ? 255 : 0;
            if (on) any = true;
        }
        if (!any) continue;
        const contours = new cv.MatVector();
        const hier = new cv.Mat();
        cv.findContours(tmpMat, contours, hier, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE);
        const H = hier.data32S;
        for (let i = 0; i < contours.size(); i++) {
            const ct = contours.get(i);
            if (Math.abs(cv.contourArea(ct)) < minA) { ct.delete(); continue; }
            const isHole = H[i * 4 + 3] !== -1;
            const face = c === CLS.face && isHole; // 顔の中の穴＝目・眉・口など（顔の線の上限に数える）
            const all = contourPoints(ct);
            const n = all.length;
            const isIn = all.map(([x, y]) => inside[y * w + x] > 0);
            let start = isIn.indexOf(false);
            if (start < 0) {
                // 全体が人物の内側 → 閉じた多角形
                const pts = approxPoly(ct, eps, w, h);
                if (pts) out.push({ pts, closed: true, len: cv.arcLength(ct, true), face, part: true });
            } else {
                // 内側を通る区間だけを開いた線にする
                let run = [];
                const flush = () => {
                    if (run.length >= Math.max(3, minLen)) {
                        const pts = tidyLine(run, eps);
                        if (pts) out.push({
                            pts: pts.map(([x, y]) => [(x + 0.5) / w, (y + 0.5) / h]),
                            closed: false, len: run.length, face, part: true,
                        });
                    }
                    run = [];
                };
                for (let k = 1; k <= n; k++) {
                    const j = (start + k) % n;
                    if (isIn[j]) run.push(all[j]); else flush();
                }
                flush();
            }
            ct.delete();
        }
        contours.delete();
        hier.delete();
    }
    return out;
}

// 人物の内側（少し縮めたマスクの中）だけでエッジを取り、長い線だけを直線化する
function edgeLines(w, h, hPx, sPx) {
    const out = [];
    if (!edgesReady) return out;
    cv.bitwise_and(edgeMat, insetMat, tmpMat);
    const contours = new cv.MatVector();
    const hier = new cv.Mat();
    cv.findContours(tmpMat, contours, hier, cv.RETR_LIST, cv.CHAIN_APPROX_NONE);
    const minLen = hPx * params.edgeMinLenPct / 100;
    const eps = Math.max(0.5, sPx * params.innerEpsPct * params.abstraction / 100);
    const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
    for (let i = 0; i < contours.size(); i++) {
        const ct = contours.get(i);
        const perim = cv.arcLength(ct, true);
        if (perim / 2 < minLen) { ct.delete(); continue; }
        const area = Math.abs(cv.contourArea(ct));
        const closed = area > perim; // 本当に輪になっている線（往復ではない）
        let pts, len;
        if (closed) {
            const p = approxPoly(ct, eps * 1.5, 1, 1);
            pts = p && p.length <= 6 ? p.map(([x, y]) => [x - 0.5, y - 0.5]) : null; // 角の多い輪はガタガタに見えるので描かない
            len = perim;
        } else {
            // 細い線の輪郭は行って戻る形なので、端から端までの片道だけにする
            const all = contourPoints(ct);
            let a = 0, b = 0, best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[0]); if (v > best) { best = v; a = j; } }
            best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[a]); if (v > best) { best = v; b = j; } }
            const seg = [];
            for (let j = a; ; j = (j + 1) % all.length) { seg.push(all[j]); if (j === b) break; }
            pts = tidyLine(seg, eps);
            len = perim / 2;
        }
        ct.delete();
        if (!pts || pts.length < 2) continue;
        let mx = 0, my = 0;
        for (const p of pts) { mx += p[0]; my += p[1]; }
        const mi = Math.round(my / pts.length) * w + Math.round(mx / pts.length);
        const face = !!(classMap && classMap[mi] === CLS.face);
        out.push({
            pts: pts.map(([x, y]) => [(x + 0.5) / w, (y + 0.5) / h]),
            closed, len, face, part: false,
        });
    }
    contours.delete();
    hier.delete();
    return out;
}

// 体の前にある腕の輪郭を、腕の骨（肩→肘→手首）に沿った帯の中のエッジから取る。
// 腕が体の外に出ているときは外側の輪郭で描けているので、骨の中ほどが体の内側にあるときだけ探す
const ARM_BONES = [[11, 13], [13, 15], [12, 14], [14, 16]];
function armLines(track, w, h) {
    const lm = track.lm, out = [];
    if (!lm || !edgesReady) return out;
    const vis = (p) => p && (p.visibility === undefined || p.visibility > 0.5);
    const ins = insetMat.data;
    for (const [a, b] of ARM_BONES) {
        const A = lm[a], B = lm[b];
        if (!vis(A) || !vis(B)) continue;
        const ax0 = A.x * w, ay0 = A.y * h, bx0 = B.x * w, by0 = B.y * h;
        const L = Math.hypot(bx0 - ax0, by0 - ay0);
        if (L < 8) continue;
        const mx = Math.round((ax0 + bx0) / 2), my = Math.round((ay0 + by0) / 2);
        if (mx < 0 || my < 0 || mx >= w || my >= h || !ins[my * w + mx]) continue;
        const ux = (bx0 - ax0) / L, uy = (by0 - ay0) / L, hw = Math.max(4, L * 0.35);
        tmpMat.setTo(new cv.Scalar(0));
        const quad = cv.matFromArray(4, 1, cv.CV_32SC2, [
            Math.round(ax0 - uy * hw), Math.round(ay0 + ux * hw), Math.round(bx0 - uy * hw), Math.round(by0 + ux * hw),
            Math.round(bx0 + uy * hw), Math.round(by0 - ux * hw), Math.round(ax0 + uy * hw), Math.round(ay0 - ux * hw)]);
        const qv = new cv.MatVector();
        qv.push_back(quad);
        cv.fillPoly(tmpMat, qv, new cv.Scalar(255));
        quad.delete(); qv.delete();
        cv.bitwise_and(tmpMat, edgeMat, tmpMat);
        cv.bitwise_and(tmpMat, insetMat, tmpMat);
        const cs = new cv.MatVector(), hi = new cv.Mat();
        cv.findContours(tmpMat, cs, hi, cv.RETR_LIST, cv.CHAIN_APPROX_NONE);
        const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
        for (let i = 0; i < cs.size(); i++) {
            const c = cs.get(i);
            const all = contourPoints(c);
            c.delete();
            if (all.length < 6) continue;
            let i0 = 0, i1 = 0, best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[0]); if (v > best) { best = v; i0 = j; } }
            best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[i0]); if (v > best) { best = v; i1 = j; } }
            const seg = [];
            for (let j = i0; ; j = (j + 1) % all.length) { seg.push(all[j]); if (j === i1) break; }
            const pts = tidyLine(seg, Math.max(1, L * 0.06), 3);
            if (!pts) continue;
            const e0 = pts[0], e1 = pts[pts.length - 1];
            const len = Math.hypot(e1[0] - e0[0], e1[1] - e0[1]);
            const cos = Math.abs(((e1[0] - e0[0]) * ux + (e1[1] - e0[1]) * uy) / (len || 1));
            if (len < L * 0.35 || cos < Math.cos(Math.PI / 6)) continue; // 骨に沿っていない線は腕の輪郭ではない
            out.push({ pts: pts.map(([x, y]) => [(x + 0.5) / w, (y + 0.5) / h]), closed: false, len: len * 3, face: false, part: true });
        }
        cs.delete(); hi.delete();
    }
    return out;
}

// 関節の近くの線ほど優先度（len）を上げる
const JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
function jointPriority(track, items, w, h, scale) {
    const lm = track.lm;
    if (!lm) return;
    const ax = w / h, r = Math.max(0.02, scale * 0.07);
    const js = JOINTS.map(i => lm[i]).filter(p => p && (p.visibility === undefined || p.visibility > 0.5));
    if (!js.length) return;
    for (const it of items) {
        const n = it.pts.length, probe = [it.pts[0], it.pts[n - 1], it.pts[n >> 1]];
        let dmin = Infinity;
        for (const q of probe) for (const j of js) dmin = Math.min(dmin, Math.hypot((q[0] - j.x) * ax, q[1] - j.y));
        if (dmin < r) it.len *= 2;
    }
}

// 線を少しずつ区切って見ていき、65% 以上が輪郭や先に選んだ線のすぐそば（線の太さの 1.2 倍以内）を通る線は捨てる
function dropCrowded(lines, outers, ax, lwN) {
    const segs = [];
    const addSegs = (pts, closed) => {
        for (let k = 1; k < pts.length; k++) segs.push([pts[k - 1], pts[k]]);
        if (closed && pts.length > 2) segs.push([pts[pts.length - 1], pts[0]]);
    };
    for (const o of outers) addSegs(o, true);
    const near = lwN * 1.2;
    const distSeg = (p, [a, b]) => {
        const ax0 = a[0] * ax, bx0 = b[0] * ax, px = p[0] * ax;
        const dx = bx0 - ax0, dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1e-12;
        const t = Math.max(0, Math.min(1, ((px - ax0) * dx + (p[1] - a[1]) * dy) / L2));
        return Math.hypot(ax0 + t * dx - px, a[1] + t * dy - p[1]);
    };
    const out = [];
    for (const l of lines) {
        const samples = [];
        const pts = l.closed ? l.pts.concat([l.pts[0]]) : l.pts;
        for (let k = 1; k < pts.length; k++) {
            const a = pts[k - 1], b = pts[k];
            const L = Math.hypot((b[0] - a[0]) * ax, b[1] - a[1]);
            const m = Math.max(1, Math.ceil(L / lwN));
            for (let t = 0; t < m; t++) samples.push([a[0] + (b[0] - a[0]) * t / m, a[1] + (b[1] - a[1]) * t / m]);
        }
        if (!samples.length) continue;
        let close = 0;
        for (const p of samples) if (segs.some(sg => distSeg(p, sg) < near)) close++;
        if (close > samples.length * 0.65) continue;
        out.push(l);
        addSegs(l.pts, l.closed);
    }
    return out;
}

// 内側の線を、部位の形を優先し、長い順に上位 N 本だけ残す（顔は別の上限）
function selectInner(items, max = params.innerMax) {
    items.sort((a, b) => (b.part - a.part) || (b.len - a.len));
    const out = [];
    let face = 0;
    for (const it of items) {
        if (out.length >= max) break;
        if (it.face) {
            if (face >= params.faceMax) continue;
            face++;
        }
        out.push(it);
    }
    return out;
}

// 抽象化：短すぎる線分をまとめ、ゆるい折れを消して、長い直線だけの形にする（要素ごとに行う）。
// トンガリは足さない。形が鋭角に折れたところだけが、miter で自然に尖る。
function abstractPts(pts, closed, ax, size) {
    const minSeg = params.minSegPct / 100 * size * params.abstraction;
    const len = (p, q) => Math.hypot((p[0] - q[0]) * ax, p[1] - q[1]);
    const tips = pts.tips; // 残すとがった先（approxKeepTips）
    const isTip = (p) => !!(tips && tips.has(p[0] + ',' + p[1]));
    let out = [pts[0]];
    for (let k = 1; k < pts.length; k++) {
        if (isTip(pts[k]) || len(pts[k], out[out.length - 1]) >= minSeg || (!closed && k === pts.length - 1)) out.push(pts[k]);
    }
    if (closed && out.length > 2 && len(out[out.length - 1], out[0]) < minSeg) out.pop();
    const lim = params.mergeAngle * Math.PI / 180;
    let changed = true;
    while (changed && out.length > (closed ? 3 : 2)) {
        changed = false;
        const n = out.length;
        const keep = [];
        for (let k = 0; k < n; k++) {
            if (!closed && (k === 0 || k === n - 1)) { keep.push(out[k]); continue; }
            const A = out[(k - 1 + n) % n], B = out[k], C = out[(k + 1) % n];
            const ux = (B[0] - A[0]) * ax, uy = B[1] - A[1], vx = (C[0] - B[0]) * ax, vy = C[1] - B[1];
            const turn = Math.abs(Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy));
            if (turn < lim && !changed && !isTip(B)) { changed = true; continue; } // 1回に1点ずつ消す
            keep.push(B);
        }
        out = keep;
    }
    return out;
}

// ----------------------------------------------------------------------------
// ちらつき防止：線を前のフレームの線と対応づける
// ----------------------------------------------------------------------------
// 内側の線（服の皺・部位の境目・顔の線）は、毎フレーム出たり消えたりすると画面が点滅して見える。
//   ・前のフレームの近い線と対応づけ、点の位置を前の位置となじませる
//   ・新しく出てきた線は、数フレーム続いてから描く
//   ・消えた線は、少しの間そのまま描き続ける（人の動きに合わせて一緒に動かす）
// 静止とみなす動きの大きさ（映像の高さ＝1）
function stillDist() { return lineWidthN() * params.stillPct / 100; }
// 人の重心の動き。重心は切り抜きのノイズで毎フレーム少し揺れるので、小さな動きは 0 にする（画面が揺れて見えないように）
function centerShift(track, key) {
    const c = track.center || { x: 0, y: 0 };
    const pc = track[key];
    if (!pc) { track[key] = { x: c.x, y: c.y }; return [0, 0]; }
    const dx = c.x - pc.x, dy = c.y - pc.y;
    if (Math.hypot(dx, dy) < stillDist()) return [0, 0]; // 基準は動かさない（ゆっくりした動きは積み重なってから反映）
    track[key] = { x: c.x, y: c.y };
    return [dx, dy];
}

function steadyLines(track, lines, ax, sN) {
    const now = performance.now();
    const [dx, dy] = centerShift(track, 'lineC');
    const still = stillDist();
    // 対応づける距離は人の大きさで決める（近づいて細かく描くときも、同じ線を同じ線として扱えるように）
    const tol = Math.max(0.015, (track.scale || sN) * 0.05);
    const a = params.lineSteady;
    const d = (p, q) => Math.hypot((p[0] - q[0]) * ax, p[1] - q[1]);
    const mid = (pts) => { let x = 0, y = 0; for (const p of pts) { x += p[0]; y += p[1]; } return [x / pts.length, y / pts.length]; };
    // 前の線を、人の動いた分だけずらす
    const prev = (track.lineMem || []).map(m => ({ ...m, pts: m.pts.map(([x, y]) => [x + dx, y + dy]), mid: [m.mid[0] + dx, m.mid[1] + dy] }));
    const used = new Set();
    const mem = [];
    for (const l of lines) {
        const m = mid(l.pts);
        let best = null, bd = tol;
        for (const p of prev) {
            if (used.has(p) || p.closed !== l.closed || (p.eye || null) !== (l.eye || null)) continue;
            const dm = d(m, p.mid);
            if (dm < bd) { bd = dm; best = p; }
        }
        let pts = l.pts, age = 1;
        if (best) {
            used.add(best);
            age = best.age + 1;
            if (best.pts.length === pts.length) {
                // 開いた線は向きが逆になっていることがあるので、近いほうの向きで混ぜる
                let ref = best.pts;
                if (!l.closed && d(pts[0], ref[0]) > d(pts[0], ref[ref.length - 1])) ref = ref.slice().reverse();
                // どの点もほとんど動いていなければ、前の線をそのまま使う（静止しているものの線が震えない）
                let move = 0;
                for (let i = 0; i < pts.length; i++) move = Math.max(move, d(pts[i], ref[i]));
                if (move < still) pts = ref.map(p => p.slice());
                else pts = pts.map((p, i) => [ref[i][0] * a + p[0] * (1 - a), ref[i][1] * a + p[1] * (1 - a)]);
            }
        }
        mem.push({ pts, closed: l.closed, eye: l.eye, mid: mid(pts), age, seen: now });
    }
    // 見えなくなった線（十分に続いていたもの）は少しの間残す
    for (const p of prev) {
        if (!used.has(p) && p.age >= params.lineBirth && now - p.seen < params.lineHoldMs) mem.push(p);
    }
    track.lineMem = mem.slice(0, 120);
    return mem.filter(m => m.age >= params.lineBirth || m.eye).map(m => ({ pts: m.pts, closed: m.closed, eye: m.eye }));
}

// 1本の線の角を、前のフレームの近い角に寄せる（輪郭の直線化で角の位置が毎フレーム揺れるのを抑える）
function snapPath(track, path, ax, sN) {
    const [dx, dy] = centerShift(track, 'pathC');
    const still = stillDist();
    const prev = track.prevPath;
    const tol = Math.max(sN * params.snapPct / 100, stillDist() * 1.5), b = params.snapBlend;
    let out = path;
    if (prev && prev.length && b > 0) {
        // 前の角を格子に入れて、近いものだけを探す
        const cell = Math.max(tol, 1e-4), grid = new Map();
        const key = (x, y) => Math.floor(x * ax / cell) + ',' + Math.floor(y / cell);
        for (const q of prev) {
            const x = q[0] + dx, y = q[1] + dy, k = key(x, y);
            if (!grid.has(k)) grid.set(k, []);
            grid.get(k).push([x, y]);
        }
        out = path.map(p => {
            const gx = Math.floor(p[0] * ax / cell), gy = Math.floor(p[1] / cell);
            let best = null, bd = tol;
            for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
                const list = grid.get((gx + i) + ',' + (gy + j));
                if (!list) continue;
                for (const q of list) {
                    const dd = Math.hypot((q[0] - p[0]) * ax, q[1] - p[1]);
                    if (dd < bd) { bd = dd; best = q; }
                }
            }
            if (!best) return p;
            // ほとんど動いていない角は、前の位置のまま（静止）。それ以上動いた角だけ、なじませながら動かす
            const np = bd < still ? [best[0], best[1]] : [best[0] * b + p[0] * (1 - b), best[1] * b + p[1] * (1 - b)];
            if (p.eye) np.eye = p.eye;
            return np;
        });
    }
    // 同じ位置に寄った点が続くと長さ 0 の線分になり、角の向きが不安定になるので除く
    const ded = [out[0]];
    for (let k = 1; k < out.length; k++) {
        const q = ded[ded.length - 1];
        if (Math.abs(out[k][0] - q[0]) > 1e-6 || Math.abs(out[k][1] - q[1]) > 1e-6) ded.push(out[k]);
    }
    track.prevPath = ded;
    return ded;
}

// 1人分の輪郭・穴・内側の線・顔のパーツを、1本の連続した線につなぐ。
// いちばん長い外側の輪郭を土台にし、残りの要素を「いま描いている線のいちばん近い点」から枝分かれさせて差し込む。
// 枝は、近い点 → 要素（閉じた形は一周、開いた線は往復）→ 近い点に戻る、の順に通る。
function linkFigure(contours, lines, ax) {
    const outers = contours.map(c => c.outer).sort((a, b) => b.length - a.length);
    if (!outers.length) return null;
    const base = outers[0];
    const path = base.concat([base[0].slice()]);
    const elems = [];
    for (const o of outers.slice(1)) elems.push({ pts: o, closed: true });
    for (const c of contours) for (const hole of c.holes) elems.push({ pts: hole, closed: true });
    for (const l of lines) elems.push({ pts: l.pts, closed: l.closed, eye: l.eye });
    const d2 = (p, q) => ((p[0] - q[0]) * ax) ** 2 + (p[1] - q[1]) ** 2;

    // 各要素について、線上のいちばん近い点を覚えておき、線が伸びたら新しい点とだけ比べる
    const check = (el, pts) => {
        const cand = el.closed ? el.pts.map((_, k) => k) : [0, el.pts.length - 1];
        for (const p of pts) {
            if (el.eye && p.eye && p.eye !== el.eye) continue; // 右目と左目を直接つながない（1本の線に見えないように）
            for (const vi of cand) {
                const v = d2(p, el.pts[vi]);
                if (v < el.d) { el.d = v; el.at = p; el.vi = vi; }
            }
        }
    };
    for (const el of elems) { el.d = Infinity; check(el, path); }

    while (elems.length) {
        let bi = 0;
        for (let k = 1; k < elems.length; k++) if (elems[k].d < elems[bi].d) bi = k;
        const el = elems.splice(bi, 1)[0];
        const i = path.indexOf(el.at);
        const n = el.pts.length;
        let seq;
        if (el.closed) {
            seq = [];
            for (let k = 0; k <= n; k++) seq.push(el.pts[(el.vi + k) % n].slice());
        } else {
            const fwd = el.vi === 0 ? el.pts : el.pts.slice().reverse();
            const back = fwd.slice(0, -1).reverse().map(q => q.slice());
            // 先端で真後ろに折り返すと端が平らになるので、戻りの最初の点を少し横にずらして、
            // 先端を細い鋭角にする（miter の針になり、参考画像のように線の端がとがる）
            // 横にずらすのは先端のごく近く（線の太さの数倍）だけ。長い区間をずらすと黒いくさび形になる
            if (params.strokeTip > 0 && back.length) {
                const E = fwd[fwd.length - 1], P = back[0];
                const dx = (P[0] - E[0]) * ax, dy = P[1] - E[1], L = Math.hypot(dx, dy);
                const d = Math.min(L * 0.4, lineWidthN() * 2.5);
                if (L > 0 && d > 0) {
                    const off = d * Math.tan(params.strokeTip * Math.PI / 180);
                    const T = [E[0] + (dx / L * d - dy / L * off) / ax, E[1] + dy / L * d + dx / L * off];
                    back.unshift(T);
                }
            }
            seq = fwd.map(q => q.slice()).concat(back); // 往復（同じ線をなぞって戻る）
        }
        if (el.eye) for (const q of seq) q.eye = el.eye;
        seq.push(el.at.slice());
        path.splice(i + 1, 0, ...seq);
        for (const other of elems) check(other, seq);
    }
    // 同じ位置が続く点を除く（長さ 0 の線分は角の向きが不安定になる）
    const out = [path[0]];
    for (let k = 1; k < path.length; k++) {
        const q = out[out.length - 1];
        if (Math.abs(path[k][0] - q[0]) > 1e-6 || Math.abs(path[k][1] - q[1]) > 1e-6) out.push(path[k]);
    }
    return out;
}

// ----------------------------------------------------------------------------
// 顔のパーツ（目・眉・鼻・口）— MediaPipe Face Landmarker の点から直線の記号をつくる
// ----------------------------------------------------------------------------

const FACE_PARTS = [
    { name: 'eyeL', closed: true, idx: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466] },
    { name: 'eyeR', closed: true, idx: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246] },
    { name: 'browL', closed: false, idx: [336, 296, 334, 293, 300] },
    { name: 'browR', closed: false, idx: [107, 66, 105, 63, 70] },
    { name: 'nose', closed: false, idx: [168, 6, 197, 195, 5, 4, 98] },
    { name: 'mouth', closed: true, idx: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185] },
];

// 顔を探す。離れて立つと顔は小さいので、Pose で分かった頭のまわりを切り出し、拡大してから探す。
// Pose がないとき（全体モード）は映像全体から探す。
const faceCanvas = document.createElement('canvas');
faceCanvas.width = faceCanvas.height = 256;
const faceCtx = faceCanvas.getContext('2d');
// 顔の検出を休むフレームでは、前回の顔の線を、顔の動きの分だけずらして使う（頭の輪郭から顔が遅れて離れないように）
function predictFace(f) {
    const [vx, vy] = f.vel || [0, 0];
    if (!vx && !vy) return f;
    const sh = ([x, y]) => [x + vx, y + vy];
    return {
        ...f, center: sh(f.center),
        feats: f.feats.map(it => ({ ...it, pts: it.pts.map(sh) })),
        box: f.box && [f.box[0] + vx, f.box[1] + vy, f.box[2] + vx, f.box[3] + vy],
    };
}

function detectFaces(vw, vh, poseLms) {
    const ax = vw / vh;
    const out = [];
    if (!poseLms.length) {
        const res = faceLandmarker.detect(video);
        for (const lm of (res.faceLandmarks || [])) out.push(faceFromImage(lm, vw, vh, ax));
        return out;
    }
    for (const lm of poseLms) {
        const nose = lm[0];
        if (!nose || (nose.v !== undefined && nose.v < 0.5)) continue; // 後ろ向きなど
        const px = (p) => [p.x * vw, p.y * vh];
        const dist = (a, b) => Math.hypot(px(a)[0] - px(b)[0], px(a)[1] - px(b)[1]);
        const side = Math.max(dist(lm[7], lm[8]) * 2.6, dist(lm[11], lm[12]) * 1.1, 48);
        const [cx, cy] = px(nose);
        const x0 = cx - side / 2, y0 = cy - side / 2;
        faceCtx.fillStyle = '#808080';
        faceCtx.fillRect(0, 0, 256, 256);
        faceCtx.drawImage(video, x0, y0, side, side, 0, 0, 256, 256);
        const res = faceLandmarker.detect(faceCanvas);
        const f = res.faceLandmarks && res.faceLandmarks[0];
        if (!f) continue;
        // 切り出した座標 → 映像全体の座標（0〜1）
        const mapped = f.map(p => ({ x: (x0 + p.x * side) / vw, y: (y0 + p.y * side) / vh }));
        out.push(faceFromImage(mapped, vw, vh, ax));
    }
    return out;
}

// 頭（髪＋顔）の中の線を、実際の映像の陰影と輪郭から取る。
// 目・口をパーツとして別々に描くのではなく、頭全体を1つの絵として見て、暗い所の形をそのまま取る。
// たとえば前髪が目にかかっていれば、前髪と目は1つの暗い形になり、その境目は描かない。
//   陰影：顔の肌より暗い部分（髪・前髪・目・眉・鼻の影・口・ひげ）→ 形の輪郭
//         頭の外側の輪郭と重なる部分は捨てる（外側の輪郭はすでに描いている）
//   輪郭：エッジ（まぶた・鼻すじ・唇・あごの線など）→ 開いた線
const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const FS = 256; // 頭を切り出して処理する大きさ（px）
const featCanvas = document.createElement('canvas');
featCanvas.width = featCanvas.height = FS;
const featCtx = featCanvas.getContext('2d', { willReadFrequently: true });

function faceFromImage(lm, vw, vh, ax) {
    const base = faceFeatures(lm, ax); // 位置・大きさ（と、取れなかったときの記号）
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const i of FACE_OVAL) {
        const x = lm[i].x * vw, y = lm[i].y * vh;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
    const fSide = Math.max(maxX - minX, maxY - minY);
    if (!(fSide > 8)) return base;
    // 髪まで入るよう、顔より大きく、少し上にずらして切り出す
    const side = fSide * 1.8;
    const x0 = (minX + maxX) / 2 - side / 2, y0 = (minY + maxY) / 2 - fSide * 0.18 - side / 2, k = FS / side;
    featCtx.fillStyle = '#fff';
    featCtx.fillRect(0, 0, FS, FS);
    featCtx.drawImage(video, x0, y0, side, side, 0, 0, FS, FS);
    const fPx = fSide * k; // 切り出し画像の中の顔の大きさ

    const mats = [];
    const M = (m) => (mats.push(m), m);
    const feats = [];
    let box = null;
    try {
        const rgba = M(cv.matFromImageData(featCtx.getImageData(0, 0, FS, FS)));
        const gray = M(new cv.Mat());
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);

        // 顔の肌の範囲（明るさの基準に使う）
        const skin = M(cv.Mat.zeros(FS, FS, cv.CV_8UC1));
        const flat = [];
        for (const i of FACE_OVAL) flat.push(Math.round((lm[i].x * vw - x0) * k), Math.round((lm[i].y * vh - y0) * k));
        const poly = M(cv.matFromArray(FACE_OVAL.length, 1, cv.CV_32SC2, flat));
        const polys = M(new cv.MatVector());
        polys.push_back(poly);
        cv.fillPoly(skin, polys, new cv.Scalar(255));

        // 頭の範囲＝髪と顔（切り抜きのクラスから）＋顔の輪郭。1つのかたまりとして扱う
        const head = M(new cv.Mat());
        skin.copyTo(head);
        if (classMap && procW && procH) {
            const hd = head.data;
            for (let v = 0; v < FS; v++) {
                const py = Math.floor((y0 + (v + 0.5) / k) / vh * procH);
                if (py < 0 || py >= procH) continue;
                for (let u = 0; u < FS; u++) {
                    const px = Math.floor((x0 + (u + 0.5) / k) / vw * procW);
                    if (px < 0 || px >= procW) continue;
                    const c = classMap[py * procW + px];
                    if (c === CLS.hair || c === CLS.face) hd[v * FS + u] = 255;
                }
            }
            cv.morphologyEx(head, head, cv.MORPH_CLOSE, getKernel(oddSize(fPx * 0.08)));
        }
        // 外側の輪郭と重ならないよう、少し内側だけを使う
        const inset = M(new cv.Mat());
        cv.erode(head, inset, getKernel(oddSize(fPx * 0.05)));
        const oval = M(new cv.Mat());
        cv.erode(skin, oval, getKernel(oddSize(fPx * 0.03))); // 顔の範囲（局所的な陰影を取る範囲・線の優先度）
        cv.erode(skin, skin, getKernel(oddSize(fPx * 0.08)));

        // 顔の近さ（全身が映る距離で 1）。近づくほど細かく、線の数も多くする
        const nearF = base.faceH / (0.13 * params.refBodyPct / 100);
        const eps = fPx * params.faceAbsPct / 100 * detailFactor(nearF);
        const faceMax = Math.round(params.faceMax * Math.min(3, Math.max(1, Math.pow(nearF, 0.8))));
        const toVideo = ([x, y]) => [(x0 + (x + 0.5) / k) / vw, (y0 + (y + 0.5) / k) / vh];
        const items = [];
        const minLen = fPx * 0.06 * Math.min(1, detailFactor(nearF));
        const ins = inset.data;
        const runsOf = (all, closedIfInside, len) => {
            const isIn = all.map(([x, y]) => ins[y * FS + x] > 0);
            const start = isIn.indexOf(false);
            if (start < 0) {
                if (closedIfInside) return [{ pts: all, closed: true, len }];
                return [{ pts: all, closed: false, len }];
            }
            const out = [];
            let run = [];
            const flush = () => { if (run.length >= minLen) out.push({ pts: run, closed: false, len: run.length }); run = []; };
            for (let j = 1; j <= all.length; j++) {
                const q = (start + j) % all.length;
                if (isIn[q]) run.push(all[q]); else flush();
            }
            flush();
            return out;
        };

        // 陰影：顔の肌の明るさより暗いところ（髪も目も区別しない）
        const mean = M(new cv.Mat()), sd = M(new cv.Mat());
        cv.meanStdDev(gray, mean, sd, skin);
        const dark = M(new cv.Mat());
        cv.threshold(gray, dark, mean.data64F[0] - params.faceShadow * sd.data64F[0], 255, cv.THRESH_BINARY_INV);
        cv.bitwise_and(dark, head, dark);
        // 局所的な陰影：まわりより暗いところ（目のくぼみ・まぶた・鼻の穴・口の中・唇の端・ほうれい線など）。
        // 顔の中だけで取る。どこが目でどこが口かは決めず、暗い形をそのまま取るので、表情で形が変わる
        const local = M(new cv.Mat());
        cv.adaptiveThreshold(gray, local, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV,
            oddSize(Math.max(5, fPx * 0.2)), params.faceLocal);
        cv.bitwise_and(local, oval, local);
        cv.bitwise_or(dark, local, dark);
        cv.morphologyEx(dark, dark, cv.MORPH_OPEN, getKernel(3));
        cv.morphologyEx(dark, dark, cv.MORPH_CLOSE, getKernel(oddSize(fPx * 0.03)));
        const cs = M(new cv.MatVector()), hi = M(new cv.Mat());
        cv.findContours(dark, cs, hi, cv.RETR_LIST, cv.CHAIN_APPROX_NONE);
        for (let i = 0; i < cs.size(); i++) {
            const c = M(cs.get(i));
            if (Math.abs(cv.contourArea(c)) < fPx * fPx * 0.0015) continue;
            const raw = contourPoints(c);
            // 顔の中の細長い暗い形（目・閉じた口・眉など）は、囲まずに中心を通る1本の線にする。
            // どれが目かは決めず、形が細長いかどうかだけで決める
            const line = centerLine(raw, oval.data, params.eyeLineRatio);
            if (line) {
                const pts = tidyLine(line, eps);
                if (pts) items.push({ pts, closed: false, len: cv.arcLength(c, true) });
                continue;
            }
            for (const r of runsOf(raw, true, cv.arcLength(c, true))) {
                let pts;
                if (r.closed) {
                    // 顔の外（髪の中）にある大きな閉じた形は描かない。頭の輪郭の内側にもう1つ頭があるように見え、
                    // 顔と頭が分かれて見える原因になる（髪は外側の輪郭と前髪の線だけで表す）
                    let bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity, cx = 0, cy = 0;
                    for (const [x, y] of r.pts) { bx0 = Math.min(bx0, x); bx1 = Math.max(bx1, x); by0 = Math.min(by0, y); by1 = Math.max(by1, y); cx += x; cy += y; }
                    cx = Math.round(cx / r.pts.length); cy = Math.round(cy / r.pts.length);
                    const inOval = cx >= 0 && cy >= 0 && cx < FS && cy < FS && oval.data[cy * FS + cx];
                    if (!inOval && Math.max(bx1 - bx0, by1 - by0) > fPx * 0.3) continue;
                    // 閉じた形も角の数を抑える（多いとガタガタに見える）
                    let e = eps;
                    pts = simplifyClosed(r.pts, e);
                    for (let t = 0; pts.length > 5 && t < 8; t++) { e *= 1.4; pts = simplifyClosed(r.pts, e); }
                    if (pts.length < 3) continue;
                } else {
                    pts = tidyLine(r.pts, eps);
                    if (!pts) continue;
                    pts = extendToEdge(pts, head.data, FS, FS, fPx * 0.2); // 前髪の線などを頭の輪郭まで届かせる
                }
                items.push({ pts, closed: r.closed, len: r.len });
            }
        }

        // 輪郭：頭の中のエッジ（長いものだけ）。陰影の形の縁と重なるエッジは二重になるので捨てる
        const lwPx = lineWidthN() * vh * k; // 描く線の太さ（切り出し画像の px）
        // 遠くて顔が線の太さに比べて小さいと、顔の中の線を全部描くと黒く塗りつぶしたようになる。
        // そのときは、目（まぶたの線）と口だけを、1本の直線ずつで描く（顔は消さない）
        const tinyFace = fPx < lwPx * 6;
        const rim = M(new cv.Mat());
        cv.morphologyEx(dark, rim, cv.MORPH_GRADIENT, getKernel(3));
        cv.dilate(rim, rim, getKernel(oddSize(Math.max(3, lwPx * 2))));
        const rd = rim.data;
        const edges = M(new cv.Mat());
        cv.Canny(gray, edges, params.edgeLow * 0.8, params.edgeHigh * 0.8);
        cv.bitwise_and(edges, inset, edges);
        const es = M(new cv.MatVector()), eh = M(new cv.Mat());
        cv.findContours(edges, es, eh, cv.RETR_LIST, cv.CHAIN_APPROX_NONE);
        const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
        for (let i = 0; i < es.size(); i++) {
            const c = M(es.get(i));
            const len = cv.arcLength(c, true) / 2;
            if (len < minLen) continue;
            const all = contourPoints(c);
            let a = 0, b = 0, best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[0]); if (v > best) { best = v; a = j; } }
            best = -1;
            for (let j = 0; j < all.length; j++) { const v = d2(all[j], all[a]); if (v > best) { best = v; b = j; } }
            const seg = [];
            for (let j = a; ; j = (j + 1) % all.length) { seg.push(all[j]); if (j === b) break; }
            let onRim = 0;
            for (const [x, y] of seg) if (rd[y * FS + x]) onRim++;
            if (onRim > seg.length * 0.5) continue;
            const pts = tidyLine(seg, eps);
            if (pts) items.push({ pts: extendToEdge(pts, head.data, FS, FS, fPx * 0.12), closed: false, len: len * 0.7 }); // 陰影の形を優先
        }

        // 目・鼻・口：その辺り（顔の点で場所だけ決める）の中で、まわりより暗い形を探して描く。
        // 形は映像の陰影そのもの（記号ではない）なので、表情や向きでそのまま変わる。
        // 顔全体のしきい値では拾えない、薄い目・小さな口もここで拾う
        const zoneItems = [];
        const zoneRects = [];
        for (const z of FACE_ZONES) {
            const zp = z.idx.map(i => [(lm[i].x * vw - x0) * k, (lm[i].y * vh - y0) * k]);
            let zx0 = Infinity, zy0 = Infinity, zx1 = -Infinity, zy1 = -Infinity;
            for (const [x, y] of zp) { zx0 = Math.min(zx0, x); zy0 = Math.min(zy0, y); zx1 = Math.max(zx1, x); zy1 = Math.max(zy1, y); }
            const pad = fPx * 0.06;
            const rx = Math.max(0, Math.floor(zx0 - pad)), ry = Math.max(0, Math.floor(zy0 - pad));
            const rw = Math.min(FS, Math.ceil(zx1 + pad)) - rx, rh = Math.min(FS, Math.ceil(zy1 + pad)) - ry;
            if (rw < 4 || rh < 4) continue;
            zoneRects.push([rx, ry, rx + rw, ry + rh]);
            let cx = 0, cy = 0;
            for (const i of z.c) { cx += (lm[i].x * vw - x0) * k; cy += (lm[i].y * vh - y0) * k; }
            cx /= z.c.length; cy /= z.c.length;
            const rect = new cv.Rect(rx, ry, rw, rh);
            const roi = M(gray.roi(rect));
            const zm = M(new cv.Mat()), zs = M(new cv.Mat());
            cv.meanStdDev(roi, zm, zs);
            const zb = M(new cv.Mat());
            cv.threshold(roi, zb, zm.data64F[0] - params.faceZoneK * zs.data64F[0], 255, cv.THRESH_BINARY_INV);
            cv.morphologyEx(zb, zb, cv.MORPH_OPEN, getKernel(3));
            const zc = M(new cv.MatVector()), zh = M(new cv.Mat());
            cv.findContours(zb, zc, zh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
            let best = null, bestScore = 0;
            for (let i = 0; i < zc.size(); i++) {
                const c = M(zc.get(i));
                const area = Math.abs(cv.contourArea(c));
                if (area < fPx * fPx * 0.0015) continue;
                const pts = contourPoints(c).map(([x, y]) => [x + rx, y + ry]);
                let mx = 0, my = 0;
                for (const q of pts) { mx += q[0]; my += q[1]; }
                mx /= pts.length; my /= pts.length;
                const d = Math.hypot(mx - cx, my - cy);
                const score = area * Math.exp(-d / (fPx * 0.1)); // 大きく、目・口の中心に近い暗い形
                if (score > bestScore) { bestScore = score; best = pts; }
            }
            if (!best) continue;
            if (z.eye) {
                // 目：暗い形の「上の縁」（上まぶた）を折れ線で取る。まぶたの反り・目じりの上がり下がりがそのまま出る。
                // さらに、その中でいちばん暗い形（黒目）があれば、まぶたから下へ短い線を引く。
                // 黒目の位置（視線）と高さ（目の開き）は映像の陰影から取るので、人や表情ごとに変わる
                const lid = upperLid(best, fPx * 0.02 * detailFactor(nearF));
                if (lid) {
                    let a0 = lid[0], a2 = lid[lid.length - 1];
                    const L = Math.hypot(a2[0] - a0[0], a2[1] - a0[1]), need = lwPx * 1.6;
                    if (L > 0 && L < need) {
                        const ex = (a2[0] - a0[0]) / L * (need - L) / 2, ey = (a2[1] - a0[1]) / L * (need - L) / 2;
                        lid[0] = [a0[0] - ex, a0[1] - ey]; lid[lid.length - 1] = [a2[0] + ex, a2[1] + ey];
                    }
                    zoneItems.push({ zone: z.name, pts: lid, closed: false, eye: z.name });
                    const iris = irisTick(roi, zm.data64F[0], zs.data64F[0], best, rx, ry, lid, lwPx, fPx);
                    if (iris) zoneItems.push({ zone: z.name + 'i', pts: iris, closed: false, eye: z.name });
                    continue;
                }
            }
            const line = centerLine(best, null, params.eyeLineRatio);
            if (line) {
                // ほぼ直線の 3 点（両端と中ほど）。目じり・口角の上がり下がりは中ほどの折れで出る
                let a0 = line[0], a1 = line[Math.floor(line.length / 2)], a2 = line[line.length - 1];
                // 線の太さに対して短すぎると点になるので、最低の長さまで両側に伸ばす
                const L = Math.hypot(a2[0] - a0[0], a2[1] - a0[1]), need = lwPx * 2.4;
                if (L > 0 && L < need) {
                    const ex = (a2[0] - a0[0]) / L * (need - L) / 2, ey = (a2[1] - a0[1]) / L * (need - L) / 2;
                    a0 = [a0[0] - ex, a0[1] - ey]; a2 = [a2[0] + ex, a2[1] + ey];
                }
                zoneItems.push({ zone: z.name, pts: [a0, a1, a2], closed: false });
            } else {
                const pts = simplifyClosed(best, eps);
                if (pts.length >= 3) zoneItems.push({ zone: z.name, pts, closed: true });
            }
        }
        // 目・鼻・口の辺りにかかる、ほかの線は描かない（二重にしない）
        for (let i = items.length - 1; i >= 0; i--) {
            let mx = 0, my = 0;
            for (const q of items[i].pts) { mx += q[0]; my += q[1]; }
            mx /= items[i].pts.length; my /= items[i].pts.length;
            if (zoneRects.some(([a, b, c, d]) => mx > a && mx < c && my > b && my < d)) items.splice(i, 1);
        }

        // 線の太さより小さい形は、描くと黒い点になるだけなので捨てる
        for (let i = items.length - 1; i >= 0; i--) {
            let x0b = Infinity, x1b = -Infinity, y0b = Infinity, y1b = -Infinity;
            for (const [x, y] of items[i].pts) { x0b = Math.min(x0b, x); x1b = Math.max(x1b, x); y0b = Math.min(y0b, y); y1b = Math.max(y1b, y); }
            if (Math.max(x1b - x0b, y1b - y0b) < lwPx * 2.2) items.splice(i, 1);
        }
        // 顔の中の線を優先する（髪の長い線ばかりにならないように）
        const ov = oval.data;
        for (const it of items) {
            let mx = 0, my = 0;
            for (const q of it.pts) { mx += q[0]; my += q[1]; }
            const ix = Math.round(mx / it.pts.length), iy = Math.round(my / it.pts.length);
            if (ix >= 0 && iy >= 0 && ix < FS && iy < FS && ov[iy * FS + ix]) it.len *= 2.5;
        }
        items.sort((p, q) => q.len - p.len);
        // 目・鼻・口は前のフレームの線となじませて、ちらつきを抑える
        const zoneUse = tinyFace
            ? zoneItems.filter(z => z.zone === 'eyeR' || z.zone === 'eyeL' || z.zone === 'mouth')
                .map(z => {
                    // いちばん左と右の点を結ぶ 1 本の直線（傾き・長さは陰影の形のまま）
                    let l = z.pts[0], r = z.pts[0];
                    for (const p of z.pts) { if (p[0] < l[0]) l = p; if (p[0] > r[0]) r = p; }
                    return { ...z, closed: false, pts: [l, r] };
                })
            : zoneItems;
        for (const it of steadyZones(zoneUse.map(z => ({ ...z, pts: z.pts.map(toVideo) })), base, ax)) feats.push(it);
        if (!tinyFace) for (const it of items.slice(0, Math.max(0, faceMax - zoneItems.length))) feats.push({ pts: it.pts.map(toVideo), closed: it.closed });

        // 頭の範囲（体の内側の線のうち、ここに入るものは使わない）
        const r = cv.boundingRect(head);
        box = [(x0 + r.x / k) / vw, (y0 + r.y / k) / vh, (x0 + (r.x + r.width) / k) / vw, (y0 + (r.y + r.height) / k) / vh];
    } catch (e) {
        console.warn('頭の陰影を取得できませんでした', e);
    } finally {
        for (const m of mats) m.delete();
    }
    // 目・口の位置を決めた記号は使わない。取れた線だけを描く
    return { center: base.center, faceH: base.faceH, feats, box: feats.length || box ? box : null };
}

// 目・鼻・口を探す「場所」（Face Landmarker の点で囲む範囲）と、その中心。描く形はここから取らない
const FACE_ZONES = [
    { name: 'eyeR', eye: true, idx: [33, 133, 159, 145, 160, 144], c: [33, 133, 159, 145] },
    { name: 'eyeL', eye: true, idx: [362, 263, 386, 374, 387, 373], c: [362, 263, 386, 374] },
    { name: 'nose', idx: [4, 98, 327, 2, 48, 278], c: [2, 98, 327] },
    { name: 'mouth', idx: [61, 291, 0, 17, 37, 267, 84, 314], c: [13, 14] },
];

// 目・鼻・口の線を前のフレームの線となじませる（顔の位置・大きさに対する相対座標で混ぜるので、動いても遅れない）
let faceMemory = [];
function steadyZones(zones, base, ax) {
    const now = performance.now();
    let [cx, cy] = base.center, fh = base.faceH || 0.1;
    let mem = null, md = 0.5;
    for (const m of faceMemory) {
        const d = Math.hypot((m.cx - cx) * ax, m.cy - cy) / fh;
        if (now - m.at < 600 && d < md) { md = d; mem = m; }
    }
    // 顔の位置・大きさの検出は毎回少し揺れる。ほとんど動いていなければ前の基準をそのまま使う
    if (mem && Math.hypot((mem.cx - cx) * ax, mem.cy - cy) < stillDist() && Math.abs(mem.fh / fh - 1) < 0.04) {
        cx = mem.cx; cy = mem.cy; fh = mem.fh;
    }
    const toRel = ([x, y]) => [(x - cx) * ax / fh, (y - cy) / fh];
    const toAbs = ([u, v]) => [cx + u * fh / ax, cy + v * fh];
    const a = params.faceSteady;
    const out = [];
    const store = {};
    for (const z of zones) {
        let rel = z.pts.map(toRel);
        const prev = mem && mem.zones[z.zone];
        if (prev && prev.closed === z.closed && prev.rel.length === rel.length) {
            // ほとんど動いていなければ前の線のまま（止まっている顔の目・口が震えない）
            let move = 0;
            for (let i = 0; i < rel.length; i++) move = Math.max(move, Math.hypot(rel[i][0] - prev.rel[i][0], rel[i][1] - prev.rel[i][1]));
            const still = stillDist() / fh * 0.6;
            rel = move < still ? prev.rel.map(p => p.slice())
                : rel.map((p, i) => [prev.rel[i][0] * a + p[0] * (1 - a), prev.rel[i][1] * a + p[1] * (1 - a)]);
        }
        store[z.zone] = { rel, closed: z.closed };
        out.push({ pts: rel.map(toAbs), closed: z.closed, eye: z.eye });
    }
    if (mem) faceMemory.splice(faceMemory.indexOf(mem), 1);
    faceMemory.push({ cx, cy, fh, at: now, zones: store });
    faceMemory = faceMemory.filter(m => now - m.at < 600).slice(-8);
    return out;
}

// 閉じた形が顔の中にあって細長ければ、長い向きに沿った中心線（点列）を返す。そうでなければ null。
// 長い向きに5つに区切り、それぞれで上下の縁のまん中を取るので、目じりの下がりや口角の上がりもそのまま出る
function centerLine(raw, ovalData, ratio) {
    if (!ratio || raw.length < 6) return null;
    let mx = 0, my = 0;
    for (const [x, y] of raw) { mx += x; my += y; }
    mx /= raw.length; my /= raw.length;
    const ix = Math.round(mx), iy = Math.round(my);
    if (ovalData && (ix < 0 || iy < 0 || ix >= FS || iy >= FS || !ovalData[iy * FS + ix])) return null;
    let sxx = 0, syy = 0, sxy = 0;
    for (const [x, y] of raw) { const dx = x - mx, dy = y - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const ux = Math.cos(th), uy = Math.sin(th);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    const uv = raw.map(([x, y]) => {
        const u = (x - mx) * ux + (y - my) * uy, v = -(x - mx) * uy + (y - my) * ux;
        if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v;
        return [u, v];
    });
    if (u1 - u0 < (v1 - v0) * ratio) return null; // 細長くない（丸い・四角い形はそのまま囲む）
    const NB = 3, sum = new Array(NB).fill(0), cnt = new Array(NB).fill(0); // 3 区間：ほぼ直線（ゆるく折れる程度）
    for (const [u, v] of uv) {
        const b = Math.min(NB - 1, Math.floor((u - u0) / (u1 - u0) * NB));
        sum[b] += v; cnt[b]++;
    }
    const out = [];
    const end = (target) => { // 端の点（いちばん外側の点の高さ）
        let best = null, bd = Infinity;
        for (const [u, v] of uv) { const d = Math.abs(u - target); if (d < bd) { bd = d; best = [u, v]; } }
        return best;
    };
    const toXY = ([u, v]) => [mx + u * ux - v * uy, my + u * uy + v * ux];
    out.push(toXY(end(u0)));
    for (let b = 0; b < NB; b++) if (cnt[b]) out.push(toXY([u0 + (b + 0.5) / NB * (u1 - u0), sum[b] / cnt[b]]));
    out.push(toXY(end(u1)));
    return out;
}

// 暗い形の上の縁（上まぶた）を、長い向きに沿った折れ線（2〜4点）で返す。座標は切り出し画像の px
function upperLid(raw, eps) {
    if (raw.length < 6) return null;
    let mx = 0, my = 0;
    for (const [x, y] of raw) { mx += x; my += y; }
    mx /= raw.length; my /= raw.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const [x, y] of raw) { const dx = x - mx, dy = y - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
    let th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    if (Math.abs(th) > Math.PI / 4) th = 0; // 縦長の形（まつ毛の影など）は横向きとして扱う
    const ux = Math.cos(th), uy = Math.sin(th); // ux > 0：右向き。v は下向きが正
    let u0 = Infinity, u1 = -Infinity;
    const uv = raw.map(([x, y]) => {
        const u = (x - mx) * ux + (y - my) * uy, v = -(x - mx) * uy + (y - my) * ux;
        if (u < u0) u0 = u; if (u > u1) u1 = u;
        return [u, v];
    });
    if (!(u1 - u0 > 2)) return null;
    const NB = 6, top = new Array(NB).fill(Infinity);
    for (const [u, v] of uv) {
        const b = Math.min(NB - 1, Math.floor((u - u0) / (u1 - u0) * NB));
        if (v < top[b]) top[b] = v;
    }
    const toXY = ([u, v]) => [mx + u * ux - v * uy, my + u * uy + v * ux];
    const pts = [];
    for (let b = 0; b < NB; b++) if (top[b] < Infinity) pts.push(toXY([u0 + (b + 0.5) / NB * (u1 - u0), top[b]]));
    if (pts.length < 2) return null;
    // 両端は目じり・目がしら（いちばん外側）まで伸ばす
    const e0 = toXY([u0, top[0] < Infinity ? top[0] : 0]), e1 = toXY([u1, top[NB - 1] < Infinity ? top[NB - 1] : 0]);
    pts[0] = e0; pts[pts.length - 1] = e1;
    let out = simplifyOpen(pts, eps), e = eps;
    for (let t = 0; out.length > 4 && t < 8; t++) { e *= 1.5; out = simplifyOpen(pts, e); }
    return out;
}

// 目の辺りでいちばん暗い形（黒目・瞳）を探し、上まぶたから黒目の下の縁までの短い線を返す。なければ null
function irisTick(roi, mean, sd, eyeShape, rx, ry, lid, lwPx, fPx) {
    const mats = [];
    try {
        const b = new cv.Mat(); mats.push(b);
        cv.threshold(roi, b, mean - 1.5 * sd, 255, cv.THRESH_BINARY_INV);
        // 目の形の中だけ
        const m = cv.Mat.zeros(roi.rows, roi.cols, cv.CV_8UC1); mats.push(m);
        const flat = [];
        for (const [x, y] of eyeShape) flat.push(Math.round(x - rx), Math.round(y - ry));
        const poly = cv.matFromArray(eyeShape.length, 1, cv.CV_32SC2, flat); mats.push(poly);
        const pv = new cv.MatVector(); mats.push(pv);
        pv.push_back(poly);
        cv.fillPoly(m, pv, new cv.Scalar(255));
        cv.bitwise_and(b, m, b);
        // まつ毛の細い線を消して、太いかたまり（黒目）だけを残す
        let ey0 = Infinity, ey1 = -Infinity;
        for (const [, y] of eyeShape) { if (y < ey0) ey0 = y; if (y > ey1) ey1 = y; }
        const ks = oddSize(Math.max(3, (ey1 - ey0) * 0.35));
        if (ks) cv.morphologyEx(b, b, cv.MORPH_OPEN, getKernel(ks));
        const cs = new cv.MatVector(), hi = new cv.Mat(); mats.push(cs, hi);
        cv.findContours(b, cs, hi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
        let best = null, bestA = fPx * fPx * 0.0008;
        for (let i = 0; i < cs.size(); i++) {
            const c = cs.get(i);
            const a = Math.abs(cv.contourArea(c));
            if (a > bestA) { bestA = a; if (best) best.delete(); best = c; } else c.delete();
        }
        if (!best) return null;
        const r = cv.boundingRect(best);
        const blob = contourPoints(best).map(([x, y]) => [x + rx, y + ry]);
        best.delete();
        // 横に広すぎる形は黒目ではなく、まぶたの影
        if (r.width > r.height * 3.2) return null;
        // まぶたの線の、ある x での高さ
        const lidY = (x) => {
            for (let k = 1; k < lid.length; k++) {
                const [x0, y0] = lid[k - 1], [x1, y1] = lid[k];
                if ((x - x0) * (x - x1) <= 0 && x1 !== x0) return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
            }
            return null;
        };
        const bx0 = rx + r.x, bx1 = rx + r.x + r.width;
        const t0 = lidY(bx0), t1 = lidY(bx1);
        if (t0 == null || t1 == null) return null;
        // 黒目の下半分の縁を、左から右へ 5 つに区切って取る（黒目の大きさ・形・位置がそのまま出る）
        const NB = 5, low = new Array(NB).fill(-Infinity);
        for (const [x, y] of blob) {
            const b = Math.min(NB - 1, Math.max(0, Math.floor((x - bx0) / Math.max(1, r.width) * NB)));
            if (y > low[b]) low[b] = y;
        }
        const pts = [[bx0, t0]];
        for (let b = 0; b < NB; b++) if (low[b] > -Infinity) pts.push([bx0 + (b + 0.5) / NB * r.width, low[b]]);
        pts.push([bx1, t1]);
        const depth = Math.max(...pts.map(([x, y]) => y - (lidY(x) ?? y)));
        if (depth < lwPx * 0.9) return null; // 目を細めている・閉じている → まぶたの線だけ
        let out = simplifyOpen(pts, Math.max(1, r.height * 0.12)), e = Math.max(1, r.height * 0.12);
        for (let t = 0; out.length > 5 && t < 8; t++) { e *= 1.5; out = simplifyOpen(pts, e); }
        return out;
    } catch (e) {
        return null;
    } finally {
        for (const m of mats) m.delete();
    }
}

// 閉じた点列を直線化する（approxPolyDP）
function simplifyClosed(pts, eps) {
    const m = cv.matFromArray(pts.length, 1, cv.CV_32SC2, pts.flat());
    const ap = new cv.Mat();
    cv.approxPolyDP(m, ap, eps, true);
    const out = contourPoints(ap);
    m.delete(); ap.delete();
    return out;
}

// 1つの顔 → { center, faceH, feats: [{ pts, closed }] }（座標は 0〜1）
// 曲線をなぞらず、パーツの要所の点だけを直線で結んで記号にする。
//   目：目じり・目がしら・上まぶたの頂点の三角形（閉じていれば1本の直線）
//   眉：眉がしら・眉山・眉じりの折れ線
//   鼻：眉間 → 鼻先 → 小鼻の「く」の字
//   口：口角どうしの1本の直線（開いていれば口角・上唇・下唇の四角形）
function faceFeatures(lm, ax) {
    const P = (i) => [lm[i].x, lm[i].y];
    const dist = (a, b) => Math.hypot((a[0] - b[0]) * ax, a[1] - b[1]);
    const feats = [];
    const eye = (c1, c2, up, lo) => {
        const A = P(c1), B = P(c2), U = P(up), L = P(lo);
        if (dist(U, L) < dist(A, B) * 0.22) feats.push({ pts: [A, B], closed: false });
        else feats.push({ pts: [A, U, B], closed: true });
    };
    eye(33, 133, 159, 145);   // 右目
    eye(362, 263, 386, 374);  // 左目
    feats.push({ pts: [P(107), P(105), P(70)], closed: false });   // 右眉
    feats.push({ pts: [P(336), P(334), P(300)], closed: false });  // 左眉
    feats.push({ pts: [P(6), P(4), P(98)], closed: false });       // 鼻
    const m1 = P(61), m2 = P(291);
    if (dist(P(13), P(14)) > dist(m1, m2) * 0.18) feats.push({ pts: [m1, P(0), m2, P(17)], closed: true });
    else feats.push({ pts: [m1, m2], closed: false });
    return { center: P(1), faceH: dist(P(10), P(152)), feats };
}

// 1人分のマスク → { h: 人物の高さ(0〜1), path: 1本の線, parts: 要素の数 }
function trackToFigure(track, w, h, faces) {
    const mask = track.mask;
    // ② 二値化 → オープニング（ノイズを消す）→ クロージング（隙間を埋める）
    const thr = params.threshold;
    const bin = binMat.data;
    for (let i = 0; i < bin.length; i++) bin[i] = mask[i] >= thr ? 255 : 0;
    const s = w / 320;
    const ok = oddSize(params.openSize * s), ck = oddSize(params.closeSize * s);
    if (ok) cv.morphologyEx(binMat, binMat, cv.MORPH_OPEN, getKernel(ok));
    if (ck) cv.morphologyEx(binMat, binMat, cv.MORPH_CLOSE, getKernel(ck));

    // 人物の高さ（線の太さ・直線化の強さをこれに比例させる）
    let minY = h, maxY = -1;
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            if (bin[row + x]) { if (y < minY) minY = y; maxY = y; break; }
        }
    }
    if (maxY < 0) return null;
    const hPx = maxY - minY + 1;

    // この人の顔（鼻先がマスクの中にある顔）
    const myFaces = [];
    for (let k = faces.length - 1; k >= 0; k--) {
        const [cx, cy] = faces[k].center;
        const fx = Math.round(cx * w), fy = Math.round(cy * h);
        if (fx >= 0 && fy >= 0 && fx < w && fy < h && bin[fy * w + fx]) myFaces.push(...faces.splice(k, 1));
    }

    // 人の「大きさ」（全身の高さの見積もり。画面の高さ＝1）。
    // 画面に近づいて体が画面からはみ出しても、顔の大きさから全身の高さを見積もる
    // （額〜あごは身長の約13%）。線の太さ・抽象度はこれに比例させ、見た目の比率を一定にする
    const full = minY > h * 0.01 && maxY < h * 0.99; // 頭から足まで画面に収まっている
    const scale = updateScale(track, hPx / h, myFaces, full);
    // 直線化の基準の大きさ。近づくほど（人が大きいほど）相対的に小さくして、目鼻口・服の皺まで細かく描く。
    // 離れるほど大きくして、少ない直線にまとめる
    const near = scale / (params.refBodyPct / 100);
    const sPx = Math.min(scale * h, hPx * 3) * detailFactor(near);
    const refPx = params.refBodyPct / 100 * h; // 全身が映る距離での人物の高さ（px）

    // ③ 外側の輪郭と内側の穴（RETR_CCOMP）→ ④ 直線化 → ⑤ 小さな輪郭を捨てる
    const contours = new cv.MatVector();
    const hier = new cv.Mat();
    cv.findContours(binMat, contours, hier, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE);
    const H = hier.data32S;
    const total = w * h;
    const minA = params.minArea / 100 * total;
    const minHA = params.minHoleArea / 100 * total;
    const eps = Math.max(0.5, sPx * params.outerEpsPct * params.abstraction / 100);
    const fig = { h: hPx / h, contours: [], lines: [] };
    // 頭のまわりは細かく直線化する（横顔の鼻・あご、髪のかたまりの形を残す）
    const hb = myFaces.find(fc => fc.box);
    const headBox = hb ? [hb.box[0] * w, hb.box[1] * h, hb.box[2] * w, hb.box[3] * h] : null;

    for (let i = 0; i < contours.size(); i++) {
        if (H[i * 4 + 3] !== -1) continue;
        const c = contours.get(i);
        const outer = Math.abs(cv.contourArea(c)) >= minA ? approxKeepTips(c, eps, w, h, lineWidthN() * h, headBox) : null;
        c.delete();
        if (!outer) continue;
        const holes = [];
        if (params.showHoles) {
            let ch = H[i * 4 + 2];
            while (ch !== -1) {
                const hc = contours.get(ch);
                if (Math.abs(cv.contourArea(hc)) >= minHA) {
                    const p = approxPoly(hc, eps, w, h);
                    if (p) holes.push(p);
                }
                hc.delete();
                ch = H[ch * 4];
            }
        }
        fig.contours.push({ outer, holes });
    }
    contours.delete();
    hier.delete();
    if (!fig.contours.length) return null;

    // 内側の線（部位の境目＋人物の内側のエッジ）。外側の輪郭から少し内側の範囲だけを使う
    cv.erode(binMat, insetMat, getKernel(oddSize(Math.max(3, hPx * params.edgeInsetPct / 100))));
    let inner = [];
    // 短い線を捨てる長さは画面上で一定（近づくと、相対的に短い皺も残る）
    if (params.showParts) inner.push(...classParts(w, h, refPx, sPx));
    if (params.showEdges) inner.push(...edgeLines(w, h, refPx, sPx));
    // 顔が取れたら、顔の中のエッジや穴は使わない（二重にならないように）。
    // 頭の陰影を取れた場合は、頭の範囲（髪と顔）に入る線もすべて頭の側に任せる
    if (myFaces.some(fc => fc.feats.length)) inner = inner.filter(it => !it.face);
    for (const fc of myFaces) {
        if (!fc.box) continue;
        const [bx0, by0, bx1, by1] = fc.box;
        inner = inner.filter(it => {
            let mx = 0, my = 0;
            for (const p of it.pts) { mx += p[0]; my += p[1]; }
            mx /= it.pts.length; my /= it.pts.length;
            return !(mx > bx0 && mx < bx1 && my > by0 && my < by1);
        });
    }

    const ax = state.vw && state.vh ? state.vw / state.vh : 16 / 9;
    const sN = sPx / h;
    for (const c of fig.contours) {
        c.outer = abstractPts(c.outer, true, ax, sN);
        // 線の太さで埋まってしまう小さな穴は描かない
        c.holes = c.holes.map(hl => abstractPts(hl, true, ax, sN)).filter(hl => {
            if (hl.length < 3) return false;
            let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
            for (const [x, y] of hl) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
            return Math.min((x1 - x0) * ax, y1 - y0) >= lineWidthN() * 3.5;
        });
    }
    // 体の前にある腕（胸の前で組んだ腕・腰に当てた手など）の輪郭。参考画像では腕も自分の輪郭で描かれる
    if (params.showEdges) inner.push(...armLines(track, w, h));
    // 関節（肩・肘・手首・腰・膝・足首）の近くの線を優先する。参考画像の内側の線は、皺や袖口・裾など関節のまわりに集まる
    jointPriority(track, inner, w, h, scale);
    const reach = hPx * params.edgeInsetPct / 100 * 2.5; // 内側の線を輪郭まで伸ばす最大の長さ（px）
    // 線の太さの 3 倍より短い線は、描くと黒いかたまりになるだけなので描かない（遠くの人ほど効く）
    const lwN = lineWidthN();
    inner = inner.filter(it => {
        let L = 0;
        for (let k = 1; k < it.pts.length; k++) L += Math.hypot((it.pts[k][0] - it.pts[k - 1][0]) * w / h, it.pts[k][1] - it.pts[k - 1][1]);
        if (!it.closed) return L >= lwN * 3;
        // 閉じた小さな形（遠くの人の顔・髪の境目など）は、線の太さで中が埋まって黒い点になるので描かない
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (const [x, y] of it.pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
        return Math.min((x1 - x0) * w / h, y1 - y0) >= lwN * 3.5;
    });
    fig.lines = selectInner(inner, Math.round(params.innerMax * Math.min(2.5, Math.max(0.85, Math.pow(near, 0.8)))))
        .map(it => it.closed ? it : {
            ...it, pts: extendToEdge(it.pts.map(([x, y]) => [x * w, y * h]), binMat.data, w, h, reach).map(([x, y]) => [x / w, y / h]),
        })
        .map(({ pts, closed }) => ({ pts: abstractPts(pts, closed, ax, sN), closed }))
        .filter(l => l.pts.length >= 2);
    // 輪郭やほかの線とほぼ重なって並ぶ線は描かない（太い線どうしがくっついて黒い面になるため）
    fig.lines = dropCrowded(fig.lines, fig.contours.map(c => c.outer), ax, lineWidthN());
    for (const fc of myFaces) fig.lines.push(...fc.feats); // 目・眉・鼻・口（細かいので抽象化しすぎない）
    fig.lines = steadyLines(track, fig.lines, ax, sN);
    let path = linkFigure(fig.contours.filter(c => c.outer.length >= 3), fig.lines, ax);
    if (path) path = snapPath(track, path, ax, sN);
    if (!path) return null;
    return { h: fig.h, scale, path, parts: fig.contours.reduce((m, c) => m + 1 + c.holes.length, 0) + fig.lines.length };
}

// ----------------------------------------------------------------------------
// Frame processing
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// パネル（会場に置いた、黒い線で描かれたパスのような板）
//   ・映像の中の「まわりより暗い、細い線のかたまり」で、しばらく動かないものをパネルとみなす
//   ・人が前を通っている所（人のマスクの少し外側まで）は見えないので、前に見えていた形を覚えたまま使う
//     → 人が前を通っても、パネルは消えずに人の後ろに重なって見える
//   ・形が変わったときだけ線を作り直す（止まっているパネルの線は1画素も動かない）
//   ・線は人と同じ太さ・同じ描き方。細い線は中心線（骨格）をたどって1本の線にする
// ----------------------------------------------------------------------------

const panel = { ev: null, mask: null, built: null, lines: [], tick: 0, lastBuild: 0 };
let panelBgMat = null;

function resetPanels() {
    panel.ev = null; panel.mask = null; panel.built = null; panel.lines = []; panel.tick = 0;
    if (panelBgMat) { panelBgMat.delete(); panelBgMat = null; }
}

// Zhang-Suen の細線化（0/1 の画像をその場で1画素幅にする。縁の1画素は 0 にしておく）
function thinImage(img, W, H) {
    const del = [];
    let changed = true;
    while (changed) {
        changed = false;
        for (let pass = 0; pass < 2; pass++) {
            del.length = 0;
            for (let y = 1; y < H - 1; y++) {
                for (let x = 1, i = y * W + 1; x < W - 1; x++, i++) {
                    if (!img[i]) continue;
                    const p2 = img[i - W], p3 = img[i - W + 1], p4 = img[i + 1], p5 = img[i + W + 1];
                    const p6 = img[i + W], p7 = img[i + W - 1], p8 = img[i - 1], p9 = img[i - W - 1];
                    const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if (B < 2 || B > 6) continue;
                    const A = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6) + (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
                    if (A !== 1) continue;
                    if (pass === 0 ? (p2 && p4 && p6) || (p4 && p6 && p8) : (p2 && p4 && p8) || (p2 && p6 && p8)) continue;
                    del.push(i);
                }
            }
            for (const i of del) img[i] = 0;
            if (del.length) changed = true;
        }
    }
}

// 1画素幅の骨格を、端点・分かれ目から分かれ目までの折れ線に分ける
const NB8 = [[0, -1], [1, 0], [0, 1], [-1, 0], [1, -1], [1, 1], [-1, 1], [-1, -1]]; // 縦横を先に
function traceSkeleton(img, W, H) {
    const node = new Uint8Array(W * H), seen = new Uint8Array(W * H);
    const ring = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!img[i]) continue;
        let t = 0, n = 0;
        for (let k = 0; k < 8; k++) {
            const a = img[i + ring[k][1] * W + ring[k][0]], b = img[i + ring[(k + 1) % 8][1] * W + ring[(k + 1) % 8][0]];
            if (!a && b) t++;
            if (a) n++;
        }
        if (n <= 1 || t !== 2) node[i] = 1; // 端点・分かれ目
    }
    const edges = [];
    const walk = (sx, sy, x, y) => {
        const pts = [[sx, sy], [x, y]];
        let px = sx, py = sy;
        while (!node[y * W + x]) {
            seen[y * W + x] = 1;
            let nx = -1, ny = -1, end = false;
            for (const [dx, dy] of NB8) {
                const qx = x + dx, qy = y + dy, j = qy * W + qx;
                if ((qx === px && qy === py) || !img[j]) continue;
                if (node[j]) { if (pts.length > 2 || qx !== sx || qy !== sy) { nx = qx; ny = qy; end = true; break; } continue; }
                if (!seen[j] && nx < 0) { nx = qx; ny = qy; }
            }
            if (nx < 0) break;
            px = x; py = y; x = nx; y = ny;
            pts.push([x, y]);
            if (end) break;
        }
        return pts;
    };
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!img[i] || !node[i]) continue;
        for (const [dx, dy] of NB8) {
            const j = (y + dy) * W + x + dx;
            if (!img[j] || node[j] || seen[j]) continue;
            const pts = walk(x, y, x + dx, y + dy);
            const last = pts[pts.length - 1];
            edges.push({ pts, a: i, b: last[1] * W + last[0] });
        }
    }
    // 分かれ目のない輪（円など）
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!img[i] || node[i] || seen[i]) continue;
        node[i] = 1;
        for (const [dx, dy] of NB8) {
            const j = (y + dy) * W + x + dx;
            if (img[j] && !node[j] && !seen[j]) { const pts = walk(x, y, x + dx, y + dy); edges.push({ pts, a: i, b: i }); break; }
        }
    }
    return { edges, node, img };
}

// 分かれ目でいちばんまっすぐ続く線どうしをつなぎ、少ない本数の長い線にする（つなぎ目の欠けをなくす）
function chainEdges(edges) {
    const at = new Map();
    edges.forEach((e, k) => { for (const v of [e.a, e.b]) { if (!at.has(v)) at.set(v, []); at.get(v).push(k); } });
    const used = new Uint8Array(edges.length);
    const dirAt = (pts, fromStart) => {
        const n = pts.length, m = Math.min(n - 1, 6);
        const p = fromStart ? pts[0] : pts[n - 1], q = fromStart ? pts[m] : pts[n - 1 - m];
        const l = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
        return [(q[0] - p[0]) / l, (q[1] - p[1]) / l]; // 分かれ目から外へ向かう向き
    };
    const out = [];
    for (let k = 0; k < edges.length; k++) {
        if (used[k]) continue;
        used[k] = 1;
        let line = edges[k].pts.slice();
        let head = edges[k].a, tail = edges[k].b;
        for (const side of [1, 0]) { // 1 = 終わり側へのばす, 0 = 始まり側へのばす
            for (; ;) {
                const v = side ? tail : head;
                if (v === (side ? head : tail)) break; // 輪
                const cand = (at.get(v) || []).filter(c => !used[c]);
                if (!cand.length) break;
                const d0 = dirAt(line, !side);
                let best = -1, bd = -0.5; // 120° より急に曲がる所ではつながない
                let bestRev = false;
                for (const c of cand) {
                    const e = edges[c];
                    const rev = e.a !== v;
                    const d1 = dirAt(e.pts, !rev);
                    const dot = -(d0[0] * d1[0] + d0[1] * d1[1]);
                    if (dot > bd) { bd = dot; best = c; bestRev = rev; }
                }
                if (best < 0) break;
                used[best] = 1;
                const e = edges[best];
                const p = bestRev ? e.pts.slice().reverse() : e.pts;
                const nv = bestRev ? e.a : e.b;
                if (side) { line = line.concat(p.slice(1)); tail = nv; }
                else { line = p.slice().reverse().slice(0, -1).concat(line); head = nv; }
            }
        }
        out.push({ pts: line, closed: head === tail && line.length > 8 });
    }
    return out;
}

function buildPanelLines(w, h) {
    const lines = [];
    const m = new cv.Mat(h, w, cv.CV_8UC1);
    m.data.set(panel.mask);
    const labels = new cv.Mat(), statsM = new cv.Mat(), cents = new cv.Mat();
    const n = cv.connectedComponentsWithStats(m, labels, statsM, cents, 8, cv.CV_32S);
    const L = labels.data32S, S = statsM.data32S;
    const minSize = params.panelMinPct / 100 * h;
    for (let k = 1; k < n; k++) {
        const bx = S[k * 5], by = S[k * 5 + 1], bw = S[k * 5 + 2], bh = S[k * 5 + 3], area = S[k * 5 + 4];
        if (Math.max(bw, bh) < minSize) continue;
        // 小さな作業用の画像に切り出す（縁に 1 画素の余白）
        const W = bw + 2, H = bh + 2;
        const img = new Uint8Array(W * H);
        let border = 0;
        for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
            if (L[(by + y) * w + bx + x] === k) img[(y + 1) * W + x + 1] = 1;
        }
        for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
            const i = y * W + x;
            if (img[i] && (!img[i - 1] || !img[i + 1] || !img[i - W] || !img[i + W])) border++;
        }
        const thick = 2 * area / Math.max(1, border);
        // 細い線のかたまりだけ（黒く塗りつぶした大きな面＝家具・暗い服・影などは描かない）
        if (thick > Math.max(3, Math.max(bw, bh) * params.panelThin) || area > bw * bh * 0.4) continue;
        thinImage(img, W, H);
        const { edges, node } = traceSkeleton(img, W, H);
        // 短いひげ（線の太さ程度の枝）を消す
        const deg = new Map();
        for (const e of edges) for (const v of [e.a, e.b]) deg.set(v, (deg.get(v) || 0) + 1);
        const spur = Math.max(3, thick * 1.5);
        const keep = edges.filter(e => {
            const free = deg.get(e.a) === 1 || deg.get(e.b) === 1;
            return !(free && e.pts.length < spur && edges.length > 1);
        });
        const eps = Math.max(1, params.panelEpsPct / 100 * h);
        for (const c of chainEdges(keep)) {
            let pts = c.pts.map(([x, y]) => [x - 1 + bx + 0.5, y - 1 + by + 0.5]);
            if (pts.length < 2) continue;
            pts = simplifyOpen(pts, eps);
            let len = 0;
            for (let j = 1; j < pts.length; j++) len += Math.hypot(pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1]);
            if (len < Math.max(spur * 2, h * 0.015)) continue;
            lines.push({ pts: pts.map(([x, y]) => [x / w, y / h]), closed: c.closed });
        }
    }
    m.delete(); labels.delete(); statsM.delete(); cents.delete();
    return lines;
}

// 毎フレーム：暗い線の画素（panel.dark）と、「白い板か細い黒線」に見える画素（panel.look）を求める
//   暗い線：まわりの「いちばん明るい所」（板・壁の白）より panelDark 倍以上暗い画素。暗い服の人が近くに来ても基準が暗くならない
function panelPrep(w, h) {
    if (!params.panels) { panel.dark = null; panel.look = null; return; }
    const N = w * h;
    if (!edgesReady) {
        const rgba = cv.matFromImageData(procCtx.getImageData(0, 0, w, h));
        cv.cvtColor(rgba, grayMat, cv.COLOR_RGBA2GRAY);
        rgba.delete();
    }
    if (!panelBgMat || panelBgMat.cols !== w || panelBgMat.rows !== h) { if (panelBgMat) panelBgMat.delete(); panelBgMat = new cv.Mat(h, w, cv.CV_8UC1); }
    const k = oddSize(w * 0.03);
    cv.dilate(grayMat, panelBgMat, cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(k, k)));
    cv.blur(panelBgMat, panelBgMat, new cv.Size(k, k));
    const G = grayMat.data, Bg = panelBgMat.data, ratio = params.panelDark;
    if (!panel.dark || panel.dark.length !== N) { panel.dark = new Uint8Array(N); panel.look = new Uint8Array(N); }
    const D = panel.dark;
    for (let i = 0; i < N; i++) D[i] = G[i] < Bg[i] * ratio && G[i] < 150 ? 1 : 0;
    // 細い黒線 = 暗い所から、太い暗い面（暗い服・髪など。オープニングで残る所）を除いた所
    const dm = new cv.Mat(h, w, cv.CV_8UC1);
    dm.data.set(D);
    cv.morphologyEx(dm, dm, cv.MORPH_OPEN, getKernel(oddSize(w * 0.015)));
    const wide = dm.data, L = panel.look;
    for (let i = 0; i < N; i++) L[i] = (D[i] && !wide[i]) ? 2 : (G[i] >= Bg[i] * 0.88 ? 1 : 0);
    dm.delete();
}

// 人の候補が、パネルに描かれた人の絵か（ほとんどが「白い板」と「細い黒線」で、細い黒線が 1 割以上）
//   パネルの絵を骨格・切り抜きのモデルが人と見まちがえることがあるので、人として描かない
function looksLikePanel(mask) {
    const L = panel.look;
    if (!L || !mask || mask.length !== L.length) return false;
    let n = 0, white = 0, line = 0;
    for (let i = 0; i < mask.length; i++) {
        if (mask[i] < 0.5) continue;
        n++;
        if (L[i] === 1) white++; else if (L[i] === 2) line++;
    }
    return n > 80 && (white + line) / n > params.panelLook && line / n > 0.1;
}

// 作り直した線のうち、前の線とほとんど同じもの（全部の点が tol 以内）は前の線をそのまま使う（止まっている線を動かさない）
function keepSteady(old, lines, tol) {
    const dist = (p, l) => {
        let best = Infinity;
        for (let j = 1; j < l.length; j++) {
            const a = l[j - 1], b = l[j], dx = b[0] - a[0], dy = b[1] - a[1];
            const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
            best = Math.min(best, Math.hypot(a[0] + dx * t - p[0], a[1] + dy * t - p[1]));
        }
        return best;
    };
    const used = new Set();
    return lines.map(l => {
        for (let k = 0; k < old.length; k++) {
            if (used.has(k) || old[k].closed !== l.closed) continue;
            const o = old[k].pts;
            if (l.pts.every(p => dist(p, o) < tol) && o.every(p => dist(p, l.pts) < tol)) { used.add(k); return old[k]; }
        }
        return l;
    });
}

function updatePanels(w, h, posePeople = []) {
    if (!params.panels) { if (panel.lines.length || panel.ev) resetPanels(); return; }
    const N = w * h;
    if (!panel.ev || panel.ev.length !== N) {
        resetPanels();
        panel.ev = new Float32Array(N); panel.mask = new Uint8Array(N); panel.built = new Uint8Array(N);
    }
    if (panel.tick++ % 3) return; // 形の更新の 3 回に 1 回で十分（パネルは動かない）

    if (!panel.dark || panel.dark.length !== N) return;
    const D = panel.dark;

    // 人が前にいる所（人のマスクを少し広げた所）は見えないので、前の値のまま
    const occ = new Uint8Array(N);
    // 画面に描いた人と、骨格が取れた人（パネルの絵には骨格が出ない）が、パネルを隠す
    const front = tracks.filter(t => t.drawn && t.mask.length === N).map(t => t.mask)
        .concat(posePeople.filter(p => p.mask && p.mask.length === N).map(p => p.mask));
    for (const m of front) {
        for (let i = 0; i < N; i++) if (m[i] > 0.25) occ[i] = 1;
    }
    const r = Math.max(2, Math.round(w * 0.025));
    if (front.length) {
        const om = new cv.Mat(h, w, cv.CV_8UC1);
        om.data.set(occ);
        cv.dilate(om, om, getKernel(oddSize(r * 2)));
        occ.set(om.data);
        om.delete();
    }

    // 現れるのはゆっくり（約 3 秒暗いままの所だけ）、消えるのは少し早く
    const rateOn = 0.05, rateOff = 0.12;
    const ev = panel.ev, mask = panel.mask;
    for (let i = 0; i < N; i++) {
        if (occ[i]) continue;
        const d = D[i];
        ev[i] += (d - ev[i]) * (d > ev[i] ? rateOn : rateOff);
        // しばらく暗いままの所だけ（人の影・通りすぎた物は出さない）。境目のちらつきはヒステリシスで抑える
        if (ev[i] > 0.6) mask[i] = 1; else if (ev[i] < 0.4) mask[i] = 0;
    }

    // 形が変わったときだけ線を作り直す
    let diff = 0, on = 0;
    for (let i = 0; i < N; i++) { if (mask[i] !== panel.built[i]) diff++; on += mask[i]; }
    if (diff > Math.max(12, on * 0.01)) {
        panel.built.set(mask);
        panel.lines = keepSteady(panel.lines, buildPanelLines(w, h), 1.5 / h);
        panel.lastBuild = performance.now();
    }
}

function processFrame() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    const w = Math.round(params.procWidth);
    const h = Math.max(2, Math.round(w * vh / vw));
    if (w !== procW || h !== procH) {
        procW = w; procH = h;
        procCanvas.width = w; procCanvas.height = h;
        allocMats(w, h);
        tracks = [];
        poseCache = null;
        resetPanels();
    }
    state.vw = vw; state.vh = vh;
    frameNo++;
    procCtx.drawImage(video, 0, 0, w, h);

    let ts = performance.now();
    if (ts <= state.lastTs) ts = state.lastTs + 1;
    state.lastTs = ts;
    const a = params.smoothing;

    // ① 切り抜き
    // GPU からの読み出しが重いので、読み出すのは「背景の確率」と「画素ごとのクラス」の 2 枚だけにする
    // （以前は 6 クラス分の確率を全部読み出していた。1 フレームあたり約 25ms 軽くなる）
    let fg = null;
    const people = [];
    if (needsSegmenter()) {
        segmenter.segmentForVideo(procCanvas, ts, (res) => {
            const masks = res.confidenceMasks;
            if (!masks || !masks.length) return;
            const bg = resizeFloat(masks[0].getAsFloat32Array(), masks[0].width, masks[0].height, w, h);
            // 0 = background。1 - background = 人物（髪・肌・服・アクセサリー）
            fg = bg;
            for (let i = 0; i < fg.length; i++) fg[i] = 1 - bg[i];
            const cm = res.categoryMask;
            if (cm) {
                const cat = cm.getAsUint8Array(), cw = cm.width, chh = cm.height;
                const n = w * h;
                if (!classMap || classMap.length !== n) { classMap = new Uint8Array(n); prevCat = new Uint8Array(n); }
                // 部位の境目のちらつきを抑える：2 フレーム続けて同じクラスになったときだけ書き換える
                for (let y = 0, i = 0; y < h; y++) {
                    const row = Math.min(chh - 1, Math.floor((y + 0.5) * chh / h)) * cw;
                    for (let x = 0; x < w; x++, i++) {
                        const c = cat[row + Math.min(cw - 1, Math.floor((x + 0.5) * cw / w))];
                        if (c === prevCat[i]) classMap[i] = c;
                        prevCat[i] = c;
                    }
                }
            }
        });
    } else {
        classMap = null;
    }
    // 動きを滑らかにするため、重い骨格（Pose）と顔の検出は1フレームおきに交互に行い、
    // 行わないフレームは前の結果を使う（切り抜きは毎フレーム）
    const alt = params.alternate && params.segMode === 'hybrid';
    const runPose = !alt || !poseCache || frameNo % 2 === 0;
    let poseLms = [];
    if (needsPose() && !runPose) {
        poseLms = poseCache.lms;
        people.push(...poseCache.people.map(p => ({ ...p, stale: true })));
    } else if (needsPose()) {
        poseLandmarker.detectForVideo(procCanvas, ts, (res) => {
            for (const lm of (res.landmarks || [])) poseLms.push(lm.map(p => ({ x: p.x, y: p.y, v: p.visibility })));
            const masks = res.segmentationMasks || [];
            masks.forEach((m, i) => {
                people.push({
                    mask: resizeFloat(m.getAsFloat32Array(), m.width, m.height, w, h),
                    anchor: anchorOf(res.landmarks && res.landmarks[i]),
                    lm: res.landmarks && res.landmarks[i],
                });
            });
        });
        poseCache = { lms: poseLms, people: people.slice() };
    }

    // 顔のパーツ（目・眉・鼻・口）。小さいので元の解像度の映像で取る
    let faces = [];
    if (params.faceFeatures && faceLandmarker) {
        if (alt && runPose && faceCache) faces = faceCache.map(f => predictFace(f));
        else {
            try {
                faces = detectFaces(vw, vh, poseLms);
            } catch (e) {
                console.warn('顔のパーツを取得できませんでした', e); // 顔が取れなくても全身の線は描く
            }
            for (const f of faces) {
                // 前回の同じ顔との差（2 フレーム分の動き）を覚えておき、検出しないフレームでは 1 フレーム分だけ進める
                let best = null, bd = 0.15;
                for (const o of (faceCache || [])) {
                    const d = Math.hypot(f.center[0] - o.center[0], f.center[1] - o.center[1]);
                    if (d < bd) { bd = d; best = o; }
                }
                f.vel = best ? [(f.center[0] - best.center[0]) / 2, (f.center[1] - best.center[1]) / 2] : [0, 0];
                if (Math.hypot(f.vel[0], f.vel[1]) < stillDist() * 0.5) f.vel = [0, 0]; // 止まっている顔は先に進めない（揺れの原因）
            }
            faceCache = faces;
        }
    }

    // 内側の線用のエッジ（映像全体で1回。人ごとにマスクの内側だけ使う）
    edgesReady = false;
    if (params.showEdges) {
        const rgba = cv.matFromImageData(procCtx.getImageData(0, 0, w, h));
        cv.cvtColor(rgba, grayMat, cv.COLOR_RGBA2GRAY);
        rgba.delete();
        cv.GaussianBlur(grayMat, grayMat, new cv.Size(3, 3), 0);
        cv.Canny(grayMat, edgeMat, params.edgeLow, params.edgeHigh);
        edgesReady = true;
    }

    // パネルの絵を人と見まちがえたものは、人として扱わない
    panelPrep(w, h);
    if (panel.look) {
        for (let k = people.length - 1; k >= 0; k--) if (looksLikePanel(people[k].mask)) people.splice(k, 1);
    }

    let frameMasks;
    if (params.segMode === 'merged') frameMasks = fg ? [{ anchor: null, mask: fg }] : [];
    else if (params.segMode === 'person') frameMasks = people;
    else frameMasks = composeHybrid(fg, people, w, h);
    if (panel.look) frameMasks = frameMasks.filter(fm => !looksLikePanel(fm.mask));

    // ② 時間方向の平滑化 → ③〜⑤ 輪郭化
    updateTracks(frameMasks);
    const next = [];
    const pool = faces.slice();
    for (const t of tracks) {
        const f = trackToFigure(t, w, h, pool);
        t.drawn = !!f; // 画面に描いた人だけがパネルを隠す（パネルの絵を人と見まちがえた、描かない塊は隠さない）
        if (f) next.push(f);
    }
    figures = next;
    updatePanels(w, h, people);
    stats.paths = figures.length;
    stats.parts = figures.reduce((n, f) => n + f.parts, 0);
}

// Camera Selection Logic
const cameraSelect = document.getElementById('cameraSelect');
const CAMERA_LABEL_KEY = 'passpeople.cameraLabel';
const NIKON_LABEL_RE = /nikon|ニコン/i;

function loadSavedCameraLabel() {
    try { return localStorage.getItem(CAMERA_LABEL_KEY) || ''; } catch (e) { return ''; }
}
function saveCameraLabel(label) {
    try { localStorage.setItem(CAMERA_LABEL_KEY, label || ''); } catch (e) { }
}

async function getCameras() {
    if (!cameraSelect || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        // 権限未許可のブラウザでは deviceId が空のダミーが返るため除外する
        const videoDevices = devices.filter(d => d.kind === 'videoinput' && d.deviceId);

        // Preserve current selection if any (PCが変わってもラベル名で外部カメラを復元)
        const currentVal = cameraSelect.value;
        const savedLabel = loadSavedCameraLabel();
        cameraSelect.innerHTML = '<option value="">デフォルト</option>';

        let matched = false;
        videoDevices.forEach((device, index) => {
            const option = document.createElement('option');
            option.value = device.deviceId;
            option.text = device.label || `カメラ ${index + 1}`;
            if (!matched && device.deviceId === currentVal) {
                option.selected = true;
                matched = true;
            }
            cameraSelect.appendChild(option);
        });
        if (!matched && savedLabel) {
            const opt = Array.from(cameraSelect.options).find(o => o.value && o.text === savedLabel);
            if (opt) { opt.selected = true; matched = true; }
        }
        // 未選択ならニコンのカメラ（UVC接続 / Nikon Webcam Utility）を優先して選択
        const nikonOpt = Array.from(cameraSelect.options).find(o => o.value && NIKON_LABEL_RE.test(o.text));
        if (!matched && !state.streaming && nikonOpt) nikonOpt.selected = true;

        // ニコンが見つからない時だけ接続方法のヒントを表示
        const hint = document.getElementById('cameraHint');
        if (hint) hint.classList.toggle('hidden', !!nikonOpt);
        return videoDevices;
    } catch (e) {
        console.error('カメラ一覧の取得に失敗しました', e);
        return [];
    }
}

// Request permission to get labels / deviceIds, then list cameras
async function requestCameraPermissionAndList(force = false) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    const list = await getCameras();
    // 既に許可済みでラベルが取れているなら追加の起動は不要
    if (!force && list.length > 0 && list.every(d => d.label)) return;
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        stream.getTracks().forEach(track => track.stop());
    } catch (e) {
        console.warn("Permission denied or error getting labels", e);
    }
    await getCameras();
}

// Initialize camera list
requestCameraPermissionAndList();

if (cameraSelect) {
    // プルダウンを開くたびに最新の接続状況を反映（後から挿した外部カメラ対応）
    cameraSelect.addEventListener('mousedown', () => { getCameras(); });
    cameraSelect.addEventListener('focus', () => { getCameras(); });

    // 再検索ボタン：権限を取り直して一覧を更新
    const rescanBtn = document.getElementById('cameraRescanBtn');
    if (rescanBtn) {
        rescanBtn.addEventListener('click', async () => {
            if (state.streaming) {
                await getCameras();
            } else {
                await requestCameraPermissionAndList(true);
            }
        });
    }

    // Restart camera if selection changes and streaming is active
    cameraSelect.addEventListener('change', () => {
        const opt = cameraSelect.options[cameraSelect.selectedIndex];
        saveCameraLabel(opt && opt.value ? opt.text : '');
        if (state.streaming) {
            stopCamera();
            startCamera();
        }
    });
}

// Also update list when devices change (e.g. plug in a camera)
if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', getCameras);
}

// ----------------------------------------------------------------------------
// Wake Lock (Prevent screen from sleeping)
// ----------------------------------------------------------------------------

async function requestWakeLock() {
    try {
        if ('wakeLock' in navigator) {
            wakeLock = await navigator.wakeLock.request('screen');
            console.log('Screen Wake Lock acquired');
            wakeLock.addEventListener('release', () => {
                console.log('Screen Wake Lock released');
            });
        }
    } catch (err) {
        console.error(`Wake Lock error: ${err.name}, ${err.message}`);
    }
}

document.addEventListener('visibilitychange', async () => {
    if (wakeLock !== null && document.visibilityState === 'visible' && state.streaming) {
        await requestWakeLock();
    }
});

// ----------------------------------------------------------------------------
// Camera
// ----------------------------------------------------------------------------

async function startCamera() {
    if (!state.opencvReady) {
        notify('OpenCV の読み込みが完了していません。少し待ってから再度お試しください。');
        return false;
    }
    let stream;
    let selectedDeviceId = cameraSelect ? cameraSelect.value : null;

    try {
        let videoConstraints;
        if (selectedDeviceId) {
            // 一眼カメラ等の仮想カメラの場合、解像度やfacingModeを指定するとエラーになりやすいため
            // deviceIdのみを厳格に指定し、解像度はデバイスのデフォルトに任せます。
            videoConstraints = { deviceId: { exact: selectedDeviceId } };
        } else {
            videoConstraints = {
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: 'user'
            };
        }
        stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
    } catch (e) {
        console.warn("1回目の起動に失敗しました。フォールバックを試みます。", e);
        try {
            let fallbackConstraints = selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : true;
            stream = await navigator.mediaDevices.getUserMedia({ video: fallbackConstraints, audio: false });
        } catch (fallbackError) {
            console.error(fallbackError);
            notify("カメラ接続エラー: " + fallbackError.name + "\n\n【よくある原因】\n1. 他のアプリ(Zoom, OBS, カメラメーカーの公式ソフト等)がカメラを使用中\n2. ブラウザでカメラのアクセスが許可されていない\n3. ケーブル接続やカメラ本体のモード設定(動画モード等)が正しくない");
            return false;
        }
    }

    // 展示中にカメラが抜けた・止まったら、見張り役が付け直す
    const vt = stream.getVideoTracks()[0];
    if (vt) vt.addEventListener('ended', () => { console.warn('カメラの映像が途切れました'); });

    // 権限取得後に一覧を更新し、実際に使用中のカメラを選択状態にする
    try {
        await getCameras();
        const track = stream.getVideoTracks()[0];
        const activeId = track && track.getSettings ? track.getSettings().deviceId : null;
        if (activeId && cameraSelect && !cameraSelect.value) {
            const opt = Array.from(cameraSelect.options).find(o => o.value === activeId);
            if (opt) opt.selected = true;
        }
    } catch (e) {
        console.warn('カメラ一覧の更新に失敗しました', e);
    }

    try {
        video.srcObject = stream;
        await video.play();
        await new Promise((resolve) => {
            if (video.videoWidth > 0) resolve();
            else video.onloadeddata = () => resolve();
        });

        state.streaming = true;
        state.lastVideoTime = -1;
        tracks = [];
        document.body.classList.add('running');
        pokeDock();
        requestWakeLock();
        ensureModels();
        return true;
    } catch (e) {
        console.error(e);
        notify("Camera Error: " + e.message);
        return false;
    }
}

function stopCamera() {
    if (!state.streaming) return;
    state.streaming = false;
    document.body.classList.remove('running');

    const stream = video.srcObject;
    if (stream) stream.getTracks().forEach(t => t.stop());
    video.srcObject = null;

    if (wakeLock !== null) {
        wakeLock.release().then(() => { wakeLock = null; });
    }
    tracks = [];
    if (!state.frozen) figures = [];
}

startBtn.addEventListener('click', () => { if (!state.streaming) startCamera(); });
document.getElementById('stopBtn').addEventListener('click', () => {
    toggleFreeze(false);
    stopCamera();
    closeMenu();
});

// ----------------------------------------------------------------------------
// ⑥ Render — 輪郭・線ごとに独立したパス（つなぎ線なし）
// ----------------------------------------------------------------------------

function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = window.innerWidth, h = window.innerHeight;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

const INK = '#000000';    // 線は黒で固定
const PAPER = '#ffffff';  // 背景は白で固定

// 鋭い角の針（miter）が長くなりすぎないよう、角の点を角の内側へ少し引き込んで、針の先が
// 「角の位置 + 線の太さ × spikeMax」より先に出ないようにする。点はピクセル座標、lw は線の太さ（px）
function capSpikes(pts, lw) {
    const n = pts.length;
    if (n < 3 || !(params.spikeMax > 0)) return pts;
    const Lmax = lw * params.spikeMax;
    const out = pts.map(p => p.slice());
    // 同じ位置を2回以上通る点（線どうしのつなぎ目・往復の折り返し）は動かさない。
    // 1回目と2回目で引き込む向きが変わると、行きと帰りの線がずれて黒いくさび形になるため
    const seen = new Map();
    const key = (p) => Math.round(p[0] * 4) + ',' + Math.round(p[1] * 4);
    for (const p of pts) seen.set(key(p), (seen.get(key(p)) || 0) + 1);
    for (let k = 1; k < n - 1; k++) {
        const B = pts[k], A = pts[k - 1], C = pts[k + 1];
        if (seen.get(key(B)) > 1) continue;
        let ux = A[0] - B[0], uy = A[1] - B[1], wx = C[0] - B[0], wy = C[1] - B[1];
        const lu = Math.hypot(ux, uy), lw2 = Math.hypot(wx, wy);
        if (!(lu > 0 && lw2 > 0)) continue;
        ux /= lu; uy /= lu; wx /= lw2; wy /= lw2;
        const cos = Math.max(-1, Math.min(1, ux * wx + uy * wy));
        const th = Math.acos(cos); // 角の内側の角度（0 = 真後ろに折り返す）
        const ext = (lw / 2) / Math.max(1e-3, Math.sin(th / 2)); // 針の先が角の点から出る長さ
        if (ext <= Lmax) continue;
        let bx = ux + wx, by = uy + wy, bl = Math.hypot(bx, by);
        if (bl < 1e-6) { bx = ux; by = uy; bl = 1; }
        // 引き込みすぎて隣の点を越えないように
        const sh = Math.min(ext - Lmax, Math.min(lu, lw2) * 0.45);
        out[k] = [B[0] + bx / bl * sh, B[1] + by / bl * sh];
    }
    return out;
}

// トンガリが出る角度 → miterLimit（miter の長さ / 線の太さ = 1 / sin(角度/2)）
function miterLimitFor(angleDeg) {
    return 1 / Math.sin(Math.max(0.5, angleDeg) * Math.PI / 360);
}

// 参考画像（reference/ref_01〜20.png：1回目の資料、ref_21〜40.webp：2回目の資料）
const refImages = new Map();
function getRefImage(i) {
    const key = String(i).padStart(2, '0');
    if (!refImages.has(key)) {
        const img = new Image();
        img.src = `reference/ref_${key}.${i > 20 ? 'webp' : 'png'}`;
        refImages.set(key, img);
    }
    return refImages.get(key);
}

// インク量（黒い部分の割合）を測る
const inkCanvas = document.createElement('canvas');
inkCanvas.width = 160; inkCanvas.height = 90;
const inkCtx = inkCanvas.getContext('2d', { willReadFrequently: true });
let lastInk = 0;
function measureInk() {
    inkCtx.drawImage(canvas, 0, 0, inkCanvas.width, inkCanvas.height);
    const d = inkCtx.getImageData(0, 0, inkCanvas.width, inkCanvas.height).data;
    let ink = 0;
    for (let i = 0; i < d.length; i += 4) {
        if (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2] < 128) ink++;
    }
    stats.ink = Math.round(ink / (d.length / 4) * 1000) / 10;
}

let panelCanvas = null, panelCtx = null;
function render() {
    const cw = canvas.width, ch = canvas.height;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, cw, ch);

    const vw = state.vw, vh = state.vh;
    if ((figures.length || panel.lines.length) && vw) {
        // contain：カメラの映像を切らずに全部入れる（全身が画面から切れない）。cover：画面いっぱい（上下か左右が切れる）
        const sc = (params.fit === 'cover' ? Math.max(cw / vw, ch / vh) : Math.min(cw / vw, ch / vh)) * params.zoom;
        state.renderScale = sc / dpr;
        const ox = (cw - vw * sc) / 2, oy = (ch - vh * sc) / 2;
        // 線の太さは全員・どの距離でも同じ（全身が映る距離での太さ）。前後の位置で変えない。パネルも同じ太さ
        const lw = Math.max(1, Math.min(lineWidthN() * vh * sc, ch * params.maxLinePct / 100));
        const toScreen = (p) => { const q = viewPoint(p); return [q[0] * vw * sc + ox, q[1] * vh * sc + oy]; };
        // 画面の座標にしてから、針の長さを抑える
        const people = figures.map(f => capSpikes(f.path.map(toScreen), lw));
        const style = (c) => {
            c.strokeStyle = INK;
            c.lineWidth = lw;
            c.lineJoin = 'miter';           // 鋭角は黒いトゲ（針）になる
            // 針の長さが「線の太さ × spikeMax」を超える角は、針を出さずに平らに切る（長い針・場違いな棘を出さない）
            c.miterLimit = Math.min(miterLimitFor(params.spikeAngle), Math.max(1, params.spikeMax * 2));
            c.lineCap = 'butt';
        };
        const trace = (c, pts, closed) => {
            c.beginPath();
            for (let j = 0; j < pts.length; j++) {
                if (j === 0) c.moveTo(pts[j][0], pts[j][1]); else c.lineTo(pts[j][0], pts[j][1]);
            }
            if (closed) c.closePath();
        };

        // パネルは別の画用紙に描き、人の形の所をくり抜いてから重ねる（人が前に立つと、後ろのパネルが隠れる）
        if (panel.lines.length) {
            if (!panelCanvas) { panelCanvas = document.createElement('canvas'); panelCtx = panelCanvas.getContext('2d'); }
            if (panelCanvas.width !== cw || panelCanvas.height !== ch) { panelCanvas.width = cw; panelCanvas.height = ch; }
            const pc = panelCtx;
            pc.setTransform(1, 0, 0, 1, 0, 0);
            pc.globalCompositeOperation = 'source-over';
            pc.clearRect(0, 0, cw, ch);
            style(pc);
            for (const l of panel.lines) {
                trace(pc, capSpikes(l.pts.map(toScreen), lw), l.closed);
                pc.stroke();
            }
            if (people.length) {
                pc.globalCompositeOperation = 'destination-out';
                pc.fillStyle = '#000';
                for (const pts of people) { trace(pc, pts, true); pc.fill('nonzero'); }
                pc.globalCompositeOperation = 'source-over';
            }
            ctx.drawImage(panelCanvas, 0, 0);
        }

        // 1人＝1本の線。beginPath から stroke まで、途中で途切れない
        style(ctx);
        for (const pts of people) {
            trace(ctx, pts, true);
            ctx.stroke();
        }
    }

    const now = performance.now();
    if (now - lastInk >= 1000) { lastInk = now; measureInk(); }

    // 参考画像を半透明で重ねる（見比べ用）
    if (params.refShow) {
        const img = getRefImage(params.refIndex);
        if (img.complete && img.naturalWidth) {
            const s = Math.min(cw / img.naturalWidth, ch / img.naturalHeight);
            const iw = img.naturalWidth * s, ih = img.naturalHeight * s;
            ctx.globalAlpha = params.refOpacity;
            ctx.drawImage(img, (cw - iw) / 2, (ch - ih) / 2, iw, ih);
            ctx.globalAlpha = 1;
        }
    }
}

// ----------------------------------------------------------------------------
// Main loop（映像は毎フレーム、パスの形は「形の更新 fps」で間引いて更新）
// ----------------------------------------------------------------------------

let fpsFrames = 0, fpsStart = performance.now(), lastShape = 0;
function loop() {
    requestAnimationFrame(loop);
    const now = performance.now();
    if (state.streaming && !state.frozen && state.opencvReady && video.readyState >= 2 &&
        video.currentTime !== state.lastVideoTime && modelsReady() &&
        now - lastShape >= 1000 / params.shapeFps - 4) {
        state.lastVideoTime = video.currentTime;
        lastShape = now;
        try {
            processFrame();
            exhibit.errors = 0;
            exhibit.lastProcessed = now;
        } catch (e) {
            console.error('Processing Error:', e);
            exhibit.errors++;
        }
        fpsFrames++;
    }
    if (now - fpsStart >= 1000) {
        stats.fps = Math.round(fpsFrames * 1000 / (now - fpsStart));
        fpsFrames = 0; fpsStart = now;
    }
    render();
}
requestAnimationFrame(loop);

// ----------------------------------------------------------------------------
// Freeze / SVG export / Fullscreen / UI toggle
// ----------------------------------------------------------------------------

const ui = { frozen: false };

function toggleFreeze(force) {
    state.frozen = typeof force === 'boolean' ? force : !state.frozen;
    ui.frozen = state.frozen;
    const btn = document.getElementById('freezeBtn');
    if (btn) btn.classList.toggle('active', state.frozen);
    if (!state.frozen) state.lastVideoTime = -1;
    updateBadge();
}

function timestamp() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// 表示中のパスを SVG で保存（Illustrator で開ける。1人＝1本の閉じたパス）
function exportSVG() {
    if ((!figures.length && !panel.lines.length) || !state.vw) {
        showBadge('保存できるパスがありません', 2000);
        return;
    }
    const vw = state.vw, vh = state.vh;
    const f = (n) => (Math.round(n * 100) / 100).toString();
    const pt = ([x, y]) => `${f(x)} ${f(y)}`;
    // 画面で見えている太さを映像の座標に換算
    const maxW = (canvas.height * params.maxLinePct / 100) / (state.renderScale * (window.devicePixelRatio || 1));
    const sw = Math.min(lineWidthN() * vh, maxW);
    const toV = (p) => { const q = viewPoint(p); return [q[0] * vw, q[1] * vh]; };
    const people = figures.map(fig => capSpikes(fig.path.map(toV), sw));
    const paths = people.map((P, i) =>
        `    <path id="person_${i + 1}" stroke-width="${f(sw)}" d="M ${P.map(pt).join(' L ')} Z"/>`).join('\n');
    // パネルは人の後ろ（人の形でくり抜くマスクをかける）
    const panelPaths = panel.lines.map((l, i) => {
        const P = capSpikes(l.pts.map(toV), sw);
        return `      <path id="panel_${i + 1}" stroke-width="${f(sw)}" d="M ${P.map(pt).join(' L ')}${l.closed ? ' Z' : ''}"/>`;
    }).join('\n');
    const panelSvg = panel.lines.length ? `  <mask id="behind" maskUnits="userSpaceOnUse" x="0" y="0" width="${vw}" height="${vh}">
    <rect x="0" y="0" width="${vw}" height="${vh}" fill="#fff" stroke="none"/>
${people.map(P => `    <path fill="#000" d="M ${P.map(pt).join(' L ')} Z"/>`).join('\n')}
  </mask>
  <g id="panels" mask="url(#behind)">
${panelPaths}
  </g>
` : '';
    const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${vw}" height="${vh}" viewBox="0 0 ${vw} ${vh}">
  <g id="SUBSTANTIALLY" fill="none" stroke="${INK}" stroke-linejoin="miter" stroke-miterlimit="${f(Math.min(miterLimitFor(params.spikeAngle), Math.max(1, params.spikeMax * 2)))}" stroke-linecap="butt">
${panelSvg}${paths}
  </g>
</svg>
`;
    const blob = new Blob([svg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `substantially_${timestamp()}.svg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showBadge(`SVG を保存しました（${stats.paths} パス）`, 2000);
}

function toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(err => console.error(err));
}

// H：UI の表示／非表示（非表示のときは三点ボタンも設定も出さず、カーソルも消す）。展示モード中も切り替えられる
function toggleUI(force) {
    const hide = typeof force === 'boolean' ? force : !document.body.classList.contains('ui-hidden');
    document.body.classList.toggle('ui-hidden', hide);
    const btn = document.getElementById('uiBtn');
    if (btn) btn.textContent = hide ? 'UIを表示（H）' : 'UIを隠す（H）';
    if (hide) {
        closeMenu();
        if (gui) gui.hide();
        if (!exhibit.on) showBadge('UI 非表示（H で表示）', 2000);
    } else {
        pokeDock();
    }
}

function toggleTune(force) {
    if (!gui) return;
    const show = typeof force === 'boolean' ? force : gui._hidden;
    gui.show(show);
    if (show) {
        closeMenu();
        document.body.classList.remove('ui-hidden');
    }
}

// 設定の値が変わったら、三点メニューと詳細設定の両方に反映
function refreshGUI() {
    if (gui) gui.controllersRecursive().forEach(c => c.updateDisplay());
    syncMenu();
}

// ---- 三点メニュー（よく使う設定だけ）
const menu = document.getElementById('menu');
const menuBtn = document.getElementById('menuBtn');
const lwRange = document.getElementById('lwRange');
const absRange = document.getElementById('absRange');
const amtRange = document.getElementById('amtRange');
const mirrorChk = document.getElementById('mirrorChk');

function syncMenu() {
    lwRange.value = params.lineWidthPct;
    absRange.value = params.abstraction;
    amtRange.value = params.innerMax;
    mirrorChk.checked = params.mirror;
    document.getElementById('lwOut').textContent = (+params.lineWidthPct).toFixed(2);
    document.getElementById('absOut').textContent = (+params.abstraction).toFixed(2);
    document.getElementById('amtOut').textContent = params.innerMax;
}
function bindMenu(el, key, parse) {
    el.addEventListener('input', () => {
        params[key] = parse(el);
        saveParams();
        refreshGUI();
    });
}
bindMenu(lwRange, 'lineWidthPct', el => parseFloat(el.value));
bindMenu(absRange, 'abstraction', el => parseFloat(el.value));
bindMenu(amtRange, 'innerMax', el => parseInt(el.value, 10));
bindMenu(mirrorChk, 'mirror', el => el.checked);
syncMenu();

function openMenu() {
    menu.classList.remove('hidden');
    menuBtn.setAttribute('aria-expanded', 'true');
    document.body.classList.add('menu-open');
}
function closeMenu() {
    menu.classList.add('hidden');
    menuBtn.setAttribute('aria-expanded', 'false');
    document.body.classList.remove('menu-open');
}
menuBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    if (menu.classList.contains('hidden')) openMenu(); else closeMenu();
});
document.addEventListener('pointerdown', (e) => {
    if (!menu.contains(e.target) && !menuBtn.contains(e.target)) closeMenu();
});

// 表示中、三点ボタンはマウスを動かしたときだけ現れ、しばらくすると消える（カーソルも）
let uiTimer = null;
function pokeDock() {
    document.body.classList.add('ui-on');
    clearTimeout(uiTimer);
    uiTimer = setTimeout(() => {
        if (document.body.classList.contains('menu-open') || menuBtn.matches(':hover')) return pokeDock();
        document.body.classList.remove('ui-on');
    }, 2500);
}
document.addEventListener('mousemove', pokeDock);
document.addEventListener('touchstart', pokeDock, { passive: true });

document.getElementById('freezeBtn').addEventListener('click', () => toggleFreeze());
document.getElementById('svgBtn').addEventListener('click', exportSVG);
document.getElementById('fullBtn').addEventListener('click', toggleFullscreen);
document.getElementById('tuneBtn').addEventListener('click', () => toggleTune(true));

document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (/INPUT|SELECT|TEXTAREA/.test(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key.toLowerCase()) {
        case 'h': toggleUI(); break;
        case 'g': toggleTune(); break;
        case ' ': e.preventDefault(); toggleFreeze(); break;
        case 's': exportSVG(); break;
        case 'f': toggleFullscreen(); break;
        case 'e': setExhibit(!exhibit.on); break;
        case 'c': toggleRecording(); break;
        case 'p': setView('projector', !view.projector); break;
        case 'v': setView('flipY', !view.flipY); break;
        case 'r': params.refShow = !params.refShow; saveParams(); refreshGUI(); break;
        case 'escape': closeMenu(); if (gui) gui.hide(); break;
        default: return;
    }
});

// ----------------------------------------------------------------------------
// 展示モード — 何時間つけっぱなしでも止まらないように、自分で見張って立て直す
//   ・三点ボタン・設定・カーソルを出さない。開始ボタンなしで自動で始まる
//   ・カメラが抜けた／映像が止まった → カメラを付け直す
//   ・処理のエラーが続く／処理が止まった → MediaPipe のモデルを作り直す
//   ・画面のスリープ防止（Wake Lock）を取り直す。静止（FREEZE）は解除する
//   ・数時間ごとに、誰も映っていないときだけページを読み込み直す（メモリをきれいにする）。
//     読み込み直すと API の全画面は解けるので、ウィンドウ自体が全画面（⌃⌘F／キオスク）のときだけ行う
//   E キーで入る／出る。URL の末尾に ?exhibit を付けて開くと、最初から展示モードで始まる
// ----------------------------------------------------------------------------

// 切り替えたときだけ隅に小さく出して、2秒で消す（展示中は何も残らない）
function setView(key, on) {
    view[key] = on;
    saveView();
    showBadge((key === 'projector' ? 'PROJECTOR: ' : 'FLIP Y: ') + (on ? 'ON' : 'OFF'), 2000);
    refreshGUI();
}

const EXHIBIT_KEY = 'substantially.exhibit';
const exhibit = { on: false, errors: 0, lastProcessed: 0, lastVT: -1, lastVTAt: 0, busy: false, lastTry: 0, emptySince: 0, loadedAt: performance.now() };

function notify(msg) {
    if (exhibit.on) { console.warn(msg); return; } // 展示中はダイアログで止めない
    alert(msg);
}

function setExhibit(on) {
    exhibit.on = on;
    try { localStorage.removeItem(EXHIBIT_KEY); } catch (e) { } // 以前の版で保存した状態を消す（開いたときは必ず UI を表示）
    if (!on && new URLSearchParams(location.search).has('exhibit')) {
        const u = new URL(location.href);
        u.searchParams.delete('exhibit');
        history.replaceState(null, '', u.toString());
    }
    document.body.classList.toggle('exhibit', on);
    toggleUI(on); // 展示モードではすべて隠す。出ると UI が戻る
    const btn = document.getElementById('exhibitBtn');
    if (btn) btn.classList.toggle('active', on);
    if (on) {
        closeMenu();
        if (gui) gui.hide();
        toggleFreeze(false);
        exhibit.lastVTAt = performance.now();
        exhibit.lastProcessed = performance.now();
        if (!state.streaming) startCamera();
    } else {
        showBadge('展示モードを終了しました', 2000);
    }
}

async function restartCamera(reason) {
    if (exhibit.busy) return;
    exhibit.busy = true;
    exhibit.lastTry = performance.now();
    console.warn('カメラを付け直します：' + reason);
    try {
        stopCamera();
        await new Promise(r => setTimeout(r, 800));
        await getCameras(); // 抜き差しで ID が変わっても、カメラの名前で選び直す
        await startCamera();
    } catch (e) {
        console.error(e);
    } finally {
        exhibit.lastVTAt = performance.now();
        exhibit.lastProcessed = performance.now();
        exhibit.busy = false;
    }
}

async function rebuildModels(reason) {
    if (exhibit.busy || modelLoading) return;
    exhibit.busy = true;
    console.warn('モデルを作り直します：' + reason);
    try {
        for (const m of [segmenter, poseLandmarker, faceLandmarker]) { try { if (m) m.close(); } catch (e) { } }
        segmenter = poseLandmarker = faceLandmarker = null;
        poseModelLoaded = null;
        classConf = null; tracks = []; poseCache = null; faceCache = null;
        state.lastTs = 0;
        await ensureModels();
    } finally {
        exhibit.errors = 0;
        exhibit.lastProcessed = performance.now();
        exhibit.busy = false;
    }
}

function windowIsFullScreen() {
    return window.innerWidth >= screen.width - 2 && window.innerHeight >= screen.height - 2;
}

setInterval(() => {
    if (!exhibit.on || exhibit.busy || !state.opencvReady) return;
    const now = performance.now();
    if (state.frozen) toggleFreeze(false);

    // カメラ
    const tr = video.srcObject && video.srcObject.getVideoTracks()[0];
    if (!state.streaming || !tr || tr.readyState === 'ended') {
        if (now - exhibit.lastTry > 5000) restartCamera('カメラが動いていない');
        return;
    }
    // 選んであるカメラ（ニコンなど）が戻ってきたら、そちらに切り替える
    const want = cameraSelect && cameraSelect.value;
    const active = tr.getSettings ? tr.getSettings().deviceId : '';
    if (want && active && want !== active && now - exhibit.lastTry > 5000) { restartCamera('選んであるカメラに戻す'); return; }
    if (video.paused) video.play().catch(() => { });
    if (video.currentTime !== exhibit.lastVT) { exhibit.lastVT = video.currentTime; exhibit.lastVTAt = now; }
    else if (now - exhibit.lastVTAt > 8000) { restartCamera('映像が止まった'); return; }

    // 処理
    if (exhibit.errors >= 30) { rebuildModels('エラーが続いた'); return; }
    if (modelsReady() && now - exhibit.lastProcessed > 15000 && document.visibilityState === 'visible') {
        rebuildModels('処理が止まった'); return;
    }
    if (!modelsReady() && !modelLoading) ensureModels();

    // スリープ防止
    if (document.visibilityState === 'visible' && (!wakeLock || wakeLock.released)) requestWakeLock();

    // 定期的な読み込み直し（誰も映っていない間だけ・録画中はしない）
    if (figures.length) exhibit.emptySince = 0;
    else if (!exhibit.emptySince) exhibit.emptySince = now;
    const hours = params.exhibitReloadH;
    let heavy = false;
    if (performance.memory && performance.memory.jsHeapSizeLimit) {
        heavy = performance.memory.usedJSHeapSize > performance.memory.jsHeapSizeLimit * 0.8;
    }
    const due = (hours > 0 && now - exhibit.loadedAt > hours * 3600e3) || heavy;
    if (due && !rec.mr && exhibit.emptySince && now - exhibit.emptySince > 5000 &&
        !document.fullscreenElement && windowIsFullScreen()) {
        const u = new URL(location.href);
        u.searchParams.set('exhibit', '');
        location.replace(u.toString());
    }
}, 2000);

// ----------------------------------------------------------------------------
// 録画 — 画面を撮るのではなく、描いている canvas をそのまま動画にする（UI は映らない）。
// 画面と同じ解像度（Retina なら 2 倍）・最大 60fps・高いビットレートで、画質をなるべく落とさない。
// Chrome / Edge では保存先を先に選び、録りながら直接ファイルに書き込む（長時間でもメモリを使わない）
// ----------------------------------------------------------------------------

const rec = { mr: null, stream: null, writable: null, chunks: [], start: 0, mime: '', ext: '', pending: Promise.resolve(), timer: null };

function recTime() {
    const t = Math.floor((performance.now() - rec.start) / 1000);
    const p = (n) => String(n).padStart(2, '0');
    return `${p(Math.floor(t / 3600))}:${p(Math.floor(t / 60) % 60)}:${p(t % 60)}`;
}

function pickRecMime() {
    if (!window.MediaRecorder) return '';
    const list = [
        'video/mp4;codecs=avc1.640034', // H.264 High（QuickTime・Premiere でそのまま開ける）
        'video/mp4;codecs=avc1',
        'video/mp4',
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm',
    ];
    return list.find(m => MediaRecorder.isTypeSupported(m)) || '';
}

async function startRecording() {
    if (rec.mr) return;
    const mime = pickRecMime();
    if (!mime) { notify('このブラウザでは録画できません（Chrome を使ってください）'); return; }
    rec.mime = mime;
    rec.ext = mime.startsWith('video/mp4') ? 'mp4' : 'webm';
    const name = `substantially_${timestamp()}.${rec.ext}`;
    rec.writable = null;
    rec.chunks = [];
    if (window.showSaveFilePicker) {
        try {
            const handle = await window.showSaveFilePicker({
                suggestedName: name,
                types: [{ description: 'Video', accept: { [mime.split(';')[0]]: ['.' + rec.ext] } }],
            });
            rec.writable = await handle.createWritable();
        } catch (e) {
            if (e.name === 'AbortError') return; // 保存先を選ばなかった → 録画しない
            console.warn('保存先に直接書き込めないため、録画後にダウンロードします', e);
        }
    }
    rec.name = name;
    rec.stream = canvas.captureStream(60);
    // 線画は圧縮しやすいが、細い斜めの線と針の先をつぶさないよう高めに取る（画素数に比例、16〜80 Mbps）
    const bps = Math.round(Math.min(80e6, Math.max(16e6, canvas.width * canvas.height * 60 * 0.12)));
    let mr;
    try {
        mr = new MediaRecorder(rec.stream, { mimeType: mime, videoBitsPerSecond: bps });
    } catch (e) {
        rec.stream.getTracks().forEach(t => t.stop());
        if (rec.writable) { try { await rec.writable.abort(); } catch (_) { } }
        notify('録画を始められませんでした：' + e.message);
        return;
    }
    rec.pending = Promise.resolve();
    mr.ondataavailable = (e) => {
        if (!e.data || !e.data.size) return;
        if (rec.writable) {
            const w = rec.writable;
            rec.pending = rec.pending.then(() => w.write(e.data)).catch(err => console.error('録画の書き込みに失敗しました', err));
        } else rec.chunks.push(e.data);
    };
    mr.onstop = async () => {
        rec.stream.getTracks().forEach(t => t.stop());
        if (rec.writable) {
            await rec.pending;
            try { await rec.writable.close(); } catch (e) { console.error(e); }
        } else {
            const blob = new Blob(rec.chunks, { type: rec.mime.split(';')[0] });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = rec.name;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 10000);
        }
        rec.chunks = [];
        rec.writable = null;
        rec.mr = null;
        clearInterval(rec.timer);
        document.body.classList.remove('recording');
        const btn = document.getElementById('recBtn');
        if (btn) { btn.classList.remove('active'); btn.textContent = 'REC'; }
        showBadge(`録画を保存しました（${rec.name}）`, 3000);
    };
    mr.onerror = (e) => { console.error('録画エラー', e); try { mr.stop(); } catch (_) { } };
    rec.mr = mr;
    rec.start = performance.now();
    mr.start(1000); // 1秒ごとに書き出す
    document.body.classList.add('recording');
    const btn = document.getElementById('recBtn');
    if (btn) { btn.classList.add('active'); btn.textContent = 'STOP REC'; }
    rec.timer = setInterval(updateBadge, 500);
    updateBadge();
    console.log(`録画開始：${canvas.width}×${canvas.height} / ${mime} / ${(bps / 1e6).toFixed(0)} Mbps`);
}

function stopRecording() {
    if (rec.mr && rec.mr.state !== 'inactive') rec.mr.stop();
}

function toggleRecording() {
    if (rec.mr) stopRecording(); else startRecording();
}

// 録画中にページを閉じそうになったら確認する（ファイルが壊れないように）
window.addEventListener('beforeunload', (e) => {
    if (rec.mr) { e.preventDefault(); e.returnValue = ''; }
});

document.getElementById('recBtn').addEventListener('click', () => { closeMenu(); toggleRecording(); });
document.getElementById('exhibitBtn').addEventListener('click', () => setExhibit(!exhibit.on));
document.getElementById('uiBtn').addEventListener('click', () => toggleUI(true));

// 普通に開いたときは UI を表示する。?exhibit を付けて開いたとき（展示用・自動の読み込み直し）だけ、
// 準備ができ次第、展示モードで自動的に始める
(function autoExhibit() {
    try { localStorage.removeItem(EXHIBIT_KEY); } catch (e) { }
    if (!new URLSearchParams(location.search).has('exhibit')) return;
    document.body.classList.add('exhibit', 'ui-hidden');
    const wait = () => {
        if (!state.opencvReady) return setTimeout(wait, 300);
        setExhibit(true);
    };
    wait();
})();

// 素材（モデル・OpenCV・フォント）を手元に保存し、ネットが切れても読み込み直せるようにする
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
    navigator.serviceWorker.register('sw.js').catch(e => console.warn('Service Worker を登録できませんでした', e));
}

// ----------------------------------------------------------------------------
// 調整パネル（lil-gui）
// ----------------------------------------------------------------------------

let gui = null;

function onModelChange() {
    tracks = [];
    if (state.streaming) ensureModels();
}

function buildGUI() {
    if (!window.lil || !window.lil.GUI) return;
    gui = new lil.GUI({ title: '詳細設定' });
    gui.hide();

    const fSeg = gui.addFolder('① 切り抜き');
    fSeg.add(params, 'segMode', {
        '人物ごと＋持ち物（推奨）': 'hybrid',
        '人物ごと（Pose のみ）': 'person',
        '全体を1つ（Multiclass のみ）': 'merged',
    }).name('方式').onChange(onModelChange);
    fSeg.add(params, 'poseModel', { '軽量 lite': 'lite', '標準 full': 'full', '高精度 heavy': 'heavy' })
        .name('Pose モデル').onChange(onModelChange);
    fSeg.add(params, 'maxPeople', 1, 6, 1).name('最大人数').onFinishChange((v) => {
        if (poseLandmarker) poseLandmarker.setOptions({ numPoses: v });
    });
    fSeg.add(params, 'procWidth', 160, 640, 16).name('処理解像度');
    fSeg.add(params, 'threshold', 0.05, 0.95, 0.01).name('マスクのしきい値');

    const fMask = gui.addFolder('② マスク整形・ちらつき');
    fMask.add(params, 'openSize', 0, 15, 1).name('ノイズ除去');
    fMask.add(params, 'closeSize', 0, 25, 1).name('すき間埋め');
    fMask.add(params, 'smoothing', 0, 0.95, 0.01).name('平滑化');
    fMask.add(params, 'shapeFps', 2, 60, 1).name('形の更新（fps）');
    fMask.add(params, 'alternate').name('骨格と顔を交互に検出（軽く・滑らかに）');
    fMask.add(params, 'exhibitReloadH', 0, 24, 1).name('展示：再読み込みの間隔（時間）');

    const fOuter = gui.addFolder('③ 外側の輪郭');
    fOuter.add(params, 'outerEpsPct', 0.1, 3, 0.05).name('直線化（身長の%）');
    fOuter.add(params, 'minArea', 0, 5, 0.05).name('最小面積（画面の%）');
    fOuter.add(params, 'showHoles').name('内側の穴（中抜き）');
    fOuter.add(params, 'minHoleArea', 0, 2, 0.01).name('穴の最小面積（%）');

    const fInner = gui.addFolder('④ 内側の線');
    fInner.add(params, 'showParts').name('部位の境目（髪・顔・手・持ち物）');
    fInner.add(params, 'showEdges').name('内側のエッジ（服の境目など）');
    fInner.add(params, 'innerMax', 0, 150, 1).name('線の本数（上限）');
    fInner.add(params, 'faceFeatures').name('目・眉・鼻・口').onChange(onModelChange);
    fInner.add(params, 'faceZoneK', 0, 2, 0.05).name('目・鼻・口の暗さのしきい値');
    fInner.add(params, 'faceSteady', 0, 0.9, 0.05).name('目・鼻・口のちらつき抑え');
    fInner.add(params, 'lineSteady', 0, 0.9, 0.05).name('線のちらつき抑え');
    fInner.add(params, 'lineBirth', 1, 10, 1).name('新しい線を描くまでのフレーム数');
    fInner.add(params, 'lineHoldMs', 0, 1000, 50).name('消えた線を残す時間（ms）');
    fInner.add(params, 'snapPct', 0, 5, 0.1).name('角を前の位置に寄せる範囲（%）');
    fInner.add(params, 'snapBlend', 0, 0.9, 0.05).name('角を寄せる強さ');
    fInner.add(params, 'stillPct', 0, 150, 5).name('静止とみなす動き（線の太さの%）');
    fInner.add(params, 'eyeLineRatio', 0, 5, 0.1).name('細長い形を線にする比（0で囲む）');
    fInner.add(params, 'faceLocal', 1, 25, 0.5).name('顔の細かな陰影（小さいほど多い）');
    fInner.add(params, 'faceShadow', 0, 2.5, 0.05).name('頭の陰影のしきい値');
    fInner.add(params, 'faceAbsPct', 1, 15, 0.5).name('頭の線の直線化（%）');
    fInner.add(params, 'faceMax', 0, 30, 1).name('頭の線の数（上限）');
    fInner.add(params, 'innerEpsPct', 0.1, 4, 0.05).name('直線化（身長の%）');
    fInner.add(params, 'linePts', 2, 8, 1).name('1本の線の点の数（上限）');
    fInner.add(params, 'straightMin', 0, 0.95, 0.05).name('ジグザグの線を捨てる度合い');
    fInner.add(params, 'edgeMinLenPct', 0.5, 20, 0.5).name('最短の線（身長の%）');
    fInner.add(params, 'edgeLow', 5, 200, 1).name('エッジ感度（下）');
    fInner.add(params, 'edgeHigh', 10, 400, 1).name('エッジ感度（上）');
    fInner.add(params, 'edgeInsetPct', 0, 8, 0.5).name('輪郭からの内側幅（%）');

    const fLook = gui.addFolder('⑤ 見た目');
    fLook.add(params, 'lineWidthPct', 0.3, 6, 0.05).name('線の太さ（身長の%）');
    fLook.add(params, 'refBodyPct', 30, 100, 1).name('全身が映るときの人の高さ（画面の%）');
    fLook.add(params, 'nearDetail', 0, 1, 0.05).name('近いほど細かく（強さ）');
    fLook.add(params, 'farAbstract', 0, 1, 0.05).name('遠いほど抽象的に（強さ）');
    fLook.add(params, 'maxLinePct', 1, 20, 0.5).name('線の太さの上限（画面の%）');
    fLook.add(params, 'abstraction', 0.3, 3, 0.05).name('抽象度');
    fLook.add(params, 'minSegPct', 0, 4, 0.05).name('最短の線分（%）');
    fLook.add(params, 'spikeAngle', 1, 60, 0.5).name('トンガリが出る角度（°）');
    fLook.add(params, 'spikeMax', 0, 12, 0.5).name('トンガリの長さの上限（線の太さ×）');
    fLook.add(params, 'strokeTip', 0, 40, 1).name('線の端のとがり（°）');
    fLook.add(params, 'tipKeep', 0, 90, 5).name('輪郭のとがりを残す角度（°）');
    fLook.add(params, 'mergeAngle', 0, 30, 0.5).name('直線にまとめる折れ（°）');
    fLook.add(params, 'mirror').name('左右反転（鏡）');
    fLook.add(view, 'projector').name('プロジェクターモード（P）').onChange(v => setView('projector', v));
    fLook.add(view, 'flipY').name('上下反転（V）').onChange(v => setView('flipY', v));
    const fPanel = gui.addFolder('⑦ パネル（会場の線の板）');
    fPanel.add(params, 'panels').name('パネルも描く');
    fPanel.add(params, 'panelMinPct', 2, 40, 1).name('最小の大きさ（%）').onChange(() => { if (panel.built) panel.built.fill(0); });
    fPanel.add(params, 'panelDark', 0.3, 0.9, 0.01).name('黒い線とみなす暗さ');
    fPanel.add(params, 'panelThin', 0.03, 0.3, 0.01).name('描く線の細さの上限').onChange(() => { if (panel.built) panel.built.fill(0); });
    fPanel.add(params, 'panelLook', 0.5, 1, 0.01).name('人の絵とみなす白さ');
    fPanel.add(params, 'panelEpsPct', 0.2, 3, 0.1).name('直線化の強さ（%）').onChange(() => { if (panel.built) panel.built.fill(0); });
    fLook.add(params, 'fit', { '映像を全部表示（切らない）': 'contain', '画面いっぱい（上下が切れる）': 'cover' }).name('表示');
    fLook.add(params, 'zoom', 0.5, 2, 0.01).name('拡大');

    const fRef = gui.addFolder('⑥ 参考画像と見比べる');
    fRef.add(params, 'refShow').name('重ねて表示（R）');
    fRef.add(params, 'refIndex', 1, 40, 1).name('参考画像の番号');
    fRef.add(params, 'refOpacity', 0, 1, 0.01).name('不透明度');
    fRef.close();

    const actions = {
        svg: exportSVG,
        fullscreen: toggleFullscreen,
        reset: () => {
            Object.assign(params, DEFAULTS);
            refreshGUI();
            if (poseLandmarker) poseLandmarker.setOptions({ numPoses: params.maxPeople });
            saveParams();
            onModelChange();
        },
    };
    const fAct = gui.addFolder('操作');
    fAct.add(ui, 'frozen').name('静止（Space）').listen().onChange((v) => toggleFreeze(v));
    fAct.add(actions, 'svg').name('SVG 書き出し（S）');
    fAct.add(actions, 'fullscreen').name('フルスクリーン（F）');
    fAct.add(actions, 'reset').name('初期値に戻す');
    fAct.add(stats, 'fps').name('形の更新 fps').listen().disable();
    fAct.add(stats, 'paths').name('人数（＝線の本数）').listen().disable();
    fAct.add(stats, 'parts').name('つないだ要素の数').listen().disable();
    fAct.add(stats, 'ink').name('インク量（%）').listen().disable();

    gui.onFinishChange(saveParams);
    gui.onChange(syncMenu);
}
buildGUI();
