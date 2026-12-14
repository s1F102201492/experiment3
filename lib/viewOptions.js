// YOLO に渡す範囲と、カメラのズーム設定。遠くの小さな信号を大きく見せるための実験用オプション

export const YOLO_VIEW_OPTIONS = [
  {
    id: "full",
    label: "全体",
    zoom: 1,
    description: "映像全体を 640 に縮小（従来どおり）",
  },
  {
    id: "center2",
    label: "中央×2",
    zoom: 2,
    description: "中央やや上を約2倍に切り出して YOLO に渡す",
  },
  {
    id: "center3",
    label: "中央×3",
    zoom: 3,
    description: "中央やや上を約3倍に切り出して YOLO に渡す",
  },
];

export const CAMERA_ZOOM_OPTIONS = [
  { id: "1", label: "なし", value: 1 },
  { id: "1.5", label: "1.5倍", value: 1.5 },
  { id: "2", label: "2倍", value: 2 },
];

// 歩行者信号は画面の上寄りに写ることが多いので、切り出しを少し上に寄せる（0=上端、0.5=中央）
const CROP_VERTICAL_BIAS = 0.28;

export function getYoloView(id) {
  return YOLO_VIEW_OPTIONS.find((item) => item.id === id) ?? YOLO_VIEW_OPTIONS[0];
}

export function computeCropRegion(videoWidth, videoHeight, viewId) {
  const view = getYoloView(viewId);
  if (view.zoom <= 1) {
    return {
      x: 0,
      y: 0,
      width: videoWidth,
      height: videoHeight,
      zoom: 1,
      viewId: view.id,
    };
  }

  const width = Math.max(1, Math.round(videoWidth / view.zoom));
  const height = Math.max(1, Math.round(videoHeight / view.zoom));
  const x = Math.round((videoWidth - width) / 2);
  const y = Math.round((videoHeight - height) * CROP_VERTICAL_BIAS);
  return {
    x: Math.max(0, Math.min(x, videoWidth - width)),
    y: Math.max(0, Math.min(y, videoHeight - height)),
    width,
    height,
    zoom: view.zoom,
    viewId: view.id,
  };
}

export function readZoomSupport(track) {
  const capabilities = track?.getCapabilities?.() ?? {};
  const settings = track?.getSettings?.() ?? {};
  const range = capabilities.zoom ?? null;
  return {
    supported: Boolean(range && typeof range.min === "number"),
    min: range?.min ?? 1,
    max: range?.max ?? 1,
    step: range?.step ?? 0.1,
    current: settings.zoom ?? null,
  };
}

function snapToStep(value, min, max, step) {
  const clamped = Math.min(max, Math.max(min, value));
  if (!step) return clamped;
  return min + Math.round((clamped - min) / step) * step;
}

export async function applyCameraZoom(track, zoomSupport, requested) {
  if (!zoomSupport?.supported) {
    return { applied: false, zoom: null, reason: "unsupported" };
  }
  const zoom = snapToStep(
    requested,
    zoomSupport.min,
    zoomSupport.max,
    zoomSupport.step,
  );
  try {
    await track.applyConstraints({ advanced: [{ zoom }] });
  } catch {
    try {
      await track.applyConstraints({ zoom });
    } catch (caught) {
      return {
        applied: false,
        zoom: null,
        reason: caught instanceof Error ? caught.message : "apply failed",
      };
    }
  }
  const settings = track.getSettings?.() ?? {};
  return {
    applied: true,
    zoom: settings.zoom ?? zoom,
    reason: null,
  };
}

// 案内用: 手ブレに強いカメラズームを優先し、非対応なら中央×2切り出しに切り替える
export const GUIDE_CAMERA_ZOOM = 2;
export const GUIDE_CAMERA_ZOOM_FALLBACK = 1.5;
export const GUIDE_CROP_VIEW_ID = "center2";

export async function chooseGuideOptics(track) {
  const zoomSupport = readZoomSupport(track);
  if (zoomSupport.supported && zoomSupport.max > 1.05) {
    const requested =
      zoomSupport.max >= GUIDE_CAMERA_ZOOM
        ? GUIDE_CAMERA_ZOOM
        : Math.max(GUIDE_CAMERA_ZOOM_FALLBACK, zoomSupport.min);
    const result = await applyCameraZoom(track, zoomSupport, requested);
    if (result.applied && result.zoom && result.zoom > 1.05) {
      return {
        method: "camera_zoom",
        cameraZoom: result.zoom,
        viewId: "full",
        zoomSupport,
        label: `カメラズーム ${Number(result.zoom).toFixed(1)}倍`,
      };
    }
  }

  return {
    method: "center_crop",
    cameraZoom: 1,
    viewId: GUIDE_CROP_VIEW_ID,
    zoomSupport,
    label: "中央切り出し×2",
  };
}
