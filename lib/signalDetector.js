import { computeCropRegion } from "@/lib/viewOptions";

const ORT_VERSION = "1.22.0";
const ORT_BASE_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ORT_SCRIPT_URL = `${ORT_BASE_URL}ort.webgpu.min.js`;

export const MODEL_URL = "/models/signal.onnx";
export const MODEL_INPUT_SIZE = 640;
export const DETECTION_THRESHOLD = 0.25;

const SIGNAL_CLASS_INFO = {
  signal_blue: { state: 1, color: "blue" },
  signal_off: { state: 0, color: null },
  signal_red: { state: 1, color: "red" },
};

// ultralytics の ONNX は metadata に names を "{0: 'a', 1: 'b'}" の形で埋め込む
function readClassNames(modelBytes) {
  const text = new TextDecoder("latin1").decode(modelBytes);
  const match = text.match(/names[\s\S]{1,4}?(\{\d+:\s*['"][\s\S]*?['"]\})/);
  if (!match) return null;
  const names = [];
  for (const [, index, , label] of match[1].matchAll(/(\d+):\s*(['"])(.*?)\2/g)) {
    names[Number(index)] = label;
  }
  return names.length ? names : null;
}

function buildClassTable(names) {
  const signalClasses = new Map();
  names.forEach((label, classId) => {
    const info = SIGNAL_CLASS_INFO[label];
    if (info) signalClasses.set(classId, { label, ...info });
  });
  return { numClasses: names.length, signalClasses };
}

let ortPromise = null;

function loadOrt() {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("ブラウザでのみ実行できます。"));
  }
  if (window.ort) return Promise.resolve(window.ort);
  if (!ortPromise) {
    ortPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = ORT_SCRIPT_URL;
      script.async = true;
      script.onload = () => {
        if (window.ort) resolve(window.ort);
        else reject(new Error("onnxruntime-web を初期化できません。"));
      };
      script.onerror = () => {
        ortPromise = null;
        reject(new Error("onnxruntime-web を読み込めません（ネットワークを確認）。"));
      };
      document.head.appendChild(script);
    });
  }
  return ortPromise;
}

function pickBestSignal(output, { numClasses, signalClasses }) {
  const { dims, data } = output;
  let best = null;

  const consider = (classId, score, getBox) => {
    const info = signalClasses.get(classId);
    if (!info || score < DETECTION_THRESHOLD) return;
    if (!best || score > best.score) {
      best = { ...info, classId, score, box: getBox() };
    }
  };

  if (dims.length === 3 && dims[2] === 6) {
    // end2end 出力: [1, max_det, (x1, y1, x2, y2, score, class)]
    for (let i = 0; i < dims[1]; i += 1) {
      const offset = i * 6;
      consider(Math.round(data[offset + 5]), data[offset + 4], () => ({
        x1: data[offset],
        y1: data[offset + 1],
        x2: data[offset + 2],
        y2: data[offset + 3],
      }));
    }
    return best;
  }

  if (dims.length === 3 && dims[1] === 4 + numClasses) {
    // 従来形式: [1, 4 + nc, anchors]（座標は cx, cy, w, h、クラス得点は 0〜1 に変換済み）
    const anchors = dims[2];
    for (let a = 0; a < anchors; a += 1) {
      for (const classId of signalClasses.keys()) {
        consider(classId, data[(4 + classId) * anchors + a], () => {
          const cx = data[a];
          const cy = data[anchors + a];
          const w = data[anchors * 2 + a];
          const h = data[anchors * 3 + a];
          return { x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 };
        });
      }
    }
    return best;
  }

  if (dims.length === 3 && dims[1] > 4 && dims[2] > dims[1]) {
    throw new Error(
      `モデルの出力のクラス数（${dims[1] - 4}）が、モデルに埋め込まれたクラス名の数（${numClasses}）と一致しません。`,
    );
  }

  throw new Error(`想定外のモデル出力形状です: [${dims.join(", ")}]`);
}

function scanClassMaxima(output, numClasses) {
  const { dims, data } = output;
  const maxima = Array.from({ length: numClasses }, () => ({ score: 0, box: null }));

  if (dims.length === 3 && dims[2] === 6) {
    for (let i = 0; i < dims[1]; i += 1) {
      const offset = i * 6;
      const classId = Math.round(data[offset + 5]);
      const score = data[offset + 4];
      if (classId < 0 || classId >= numClasses || score <= maxima[classId].score) {
        continue;
      }
      maxima[classId] = {
        score,
        box: {
          x1: data[offset],
          y1: data[offset + 1],
          x2: data[offset + 2],
          y2: data[offset + 3],
        },
      };
    }
    return maxima;
  }

  if (dims.length === 3 && dims[1] === 4 + numClasses) {
    const anchors = dims[2];
    const bestAnchor = new Array(numClasses).fill(-1);
    for (let classId = 0; classId < numClasses; classId += 1) {
      const row = (4 + classId) * anchors;
      for (let a = 0; a < anchors; a += 1) {
        if (data[row + a] > maxima[classId].score) {
          maxima[classId].score = data[row + a];
          bestAnchor[classId] = a;
        }
      }
    }
    bestAnchor.forEach((a, classId) => {
      if (a < 0) return;
      const cx = data[a];
      const cy = data[anchors + a];
      const w = data[anchors * 2 + a];
      const h = data[anchors * 3 + a];
      maxima[classId].box = {
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
      };
    });
  }
  return maxima;
}

async function fetchModel() {
  let response;
  try {
    response = await fetch(MODEL_URL);
  } catch {
    throw new Error(`YOLO モデル（${MODEL_URL}）を取得できません。`);
  }
  if (response.status === 404) {
    throw new Error(
      `YOLO モデルが見つかりません。weights.pt を ONNX に書き出し、public${MODEL_URL} に置いてください。`,
    );
  }
  if (!response.ok) {
    throw new Error(
      `YOLO モデル（${MODEL_URL}）を取得できません（${response.status}）。`,
    );
  }
  return new Uint8Array(await response.arrayBuffer());
}

export async function createSignalDetector() {
  const ort = await loadOrt();
  ort.env.wasm.wasmPaths = ORT_BASE_URL;
  const modelBytes = await fetchModel();

  const classNames = readClassNames(modelBytes);
  if (!classNames) {
    throw new Error(
      "モデルからクラス名を読み取れません。ultralytics の yolo export で書き出した ONNX を使ってください。",
    );
  }
  const classTable = buildClassTable(classNames);
  if (classTable.signalClasses.size === 0) {
    throw new Error(
      `モデルに signal_blue / signal_off / signal_red のクラスがありません（クラス: ${classNames.join(", ")}）。`,
    );
  }

  let session = null;
  let backend = null;
  let lastError = null;
  const providers = ["wasm"];

  for (const provider of providers) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: [provider],
        graphOptimizationLevel: "all",
      });
      backend = provider;
      break;
    } catch (caught) {
      lastError = caught;
    }
  }

  if (!session) {
    const reason = lastError instanceof Error ? lastError.message : "";
    throw new Error(
      `YOLO モデル（${MODEL_URL}）を読み込めません。${reason}`,
    );
  }

  const size = MODEL_INPUT_SIZE;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const input = new Float32Array(3 * size * size);

  // viewId が "center2" / "center3" のときは画面中央やや上を切り出してから 640 に載せる
  async function detect(video, { viewId = "full" } = {}) {
    const videoWidth = video.videoWidth;
    const videoHeight = video.videoHeight;
    if (!videoWidth || !videoHeight) {
      throw new Error("映像の準備ができていません。");
    }

    const crop = computeCropRegion(videoWidth, videoHeight, viewId);
    const scale = Math.min(size / crop.width, size / crop.height);
    const width = Math.round(crop.width * scale);
    const height = Math.round(crop.height * scale);
    const dx = Math.floor((size - width) / 2);
    const dy = Math.floor((size - height) / 2);

    context.fillStyle = "rgb(114, 114, 114)";
    context.fillRect(0, 0, size, size);
    context.drawImage(
      video,
      crop.x,
      crop.y,
      crop.width,
      crop.height,
      dx,
      dy,
      width,
      height,
    );
    const pixels = context.getImageData(0, 0, size, size).data;

    const area = size * size;
    for (let i = 0; i < area; i += 1) {
      input[i] = pixels[i * 4] / 255;
      input[i + area] = pixels[i * 4 + 1] / 255;
      input[i + area * 2] = pixels[i * 4 + 2] / 255;
    }

    const tensor = new ort.Tensor("float32", input, [1, 3, size, size]);
    const outputs = await session.run({ [inputName]: tensor });
    const output = outputs[outputName];
    const best = pickBestSignal(output, classTable);
    const maxima = scanClassMaxima(output, classTable.numClasses);
    output.dispose?.();

    const toVideoX = (value) =>
      Math.min(
        videoWidth,
        Math.max(0, crop.x + (value - dx) / scale),
      );
    const toVideoY = (value) =>
      Math.min(
        videoHeight,
        Math.max(0, crop.y + (value - dy) / scale),
      );
    const toVideoBox = (box) => {
      if (!box) return null;
      const x = toVideoX(box.x1);
      const y = toVideoY(box.y1);
      return { x, y, width: toVideoX(box.x2) - x, height: toVideoY(box.y2) - y };
    };

    // しきい値未満も含めた各クラスの最高得点。YOLO が「惜しかった」のかを調べるために返す
    const diagnostics = {
      video: { width: videoWidth, height: videoHeight },
      crop,
      classes: classNames.map((name, classId) => ({
        name,
        score: Number(maxima[classId].score.toFixed(3)),
        box: toVideoBox(maxima[classId].box),
      })),
    };

    if (!best) {
      return {
        state: null,
        color: null,
        label: null,
        score: null,
        box: null,
        diagnostics,
      };
    }

    return {
      state: best.state,
      color: best.color,
      label: best.label,
      score: Number(best.score.toFixed(2)),
      box: toVideoBox(best.box),
      diagnostics,
    };
  }

  return {
    backend,
    classNames,
    detect,
    release: () => session.release?.(),
  };
}
