import { DARK_LEVEL } from "@/lib/lampPosition";

// 画面全体の平均輝度（0〜255）。昼の短いシャッターでは画面が暗くても灯火は写るので、しきい値は極端な値にしておく
export const SCENE_TOO_DARK = 8;
export const SCENE_TOO_BRIGHT = 235;
export const HIGH_CLIPPED_RATIO = 0.5;

export const DIAGNOSIS = {
  exposure_unapplied: { stage: "exposure", label: "露光：設定が未反映" },
  exposure_dark: { stage: "exposure", label: "露光：画面が暗すぎ" },
  exposure_bright: { stage: "exposure", label: "露光：画面が明るすぎ" },
  box_none: { stage: "box", label: "枠：検出なし" },
  box_small: { stage: "box", label: "枠：小さすぎ" },
  color_dark: { stage: "color", label: "色：暗くて消灯扱い" },
  color_low_contrast: { stage: "color", label: "色：上下の差が小さい" },
  ok_yolo: { stage: "ok", label: "成功（YOLO）" },
  ok_position: { stage: "ok", label: "成功（明るさ）" },
  error: { stage: "error", label: "処理エラー" },
};

export const DIAGNOSIS_ORDER = Object.keys(DIAGNOSIS);

// 判定の流れ（露光 → YOLO の枠 → 赤青の判定）のどこで止まったかを1つ返す
export function diagnoseFrame({ detection, measurement, judgement, exposure, brightness }) {
  const clipped =
    measurement !== null && measurement !== undefined &&
    measurement.clipped_ratio >= HIGH_CLIPPED_RATIO;

  if (!detection?.box) {
    if (exposure?.matched === false) return { code: "exposure_unapplied", clipped };
    if (brightness !== null && brightness !== undefined) {
      if (brightness < SCENE_TOO_DARK) return { code: "exposure_dark", clipped };
      if (brightness > SCENE_TOO_BRIGHT) return { code: "exposure_bright", clipped };
    }
    return { code: "box_none", clipped };
  }
  if (judgement.method === "yolo") return { code: "ok_yolo", clipped };
  if (!measurement) return { code: "box_small", clipped };
  if (judgement.state === 1) return { code: "ok_position", clipped };

  const { top_level: top, bottom_level: bottom } = measurement;
  if (Math.max(top, bottom) < DARK_LEVEL) return { code: "color_dark", clipped };
  return { code: "color_low_contrast", clipped };
}

export function countDiagnoses(codes) {
  const counts = Object.fromEntries(DIAGNOSIS_ORDER.map((code) => [code, 0]));
  for (const code of codes) counts[code] = (counts[code] ?? 0) + 1;
  return counts;
}

export function topFailure(codes) {
  const counts = countDiagnoses(codes);
  let best = null;
  for (const code of DIAGNOSIS_ORDER) {
    if (DIAGNOSIS[code].stage === "ok" || counts[code] === 0) continue;
    if (!best || counts[code] > counts[best]) best = code;
  }
  return best ? { code: best, count: counts[best], total: codes.length } : null;
}
