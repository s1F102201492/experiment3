"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  MANUAL_SHUTTERS,
  applyDeviceExposure,
  applyManualExposure,
  MANUAL_TRACK_MODES,
  NIGHT_SCENE_LEVEL,
  calibrateForScene,
  exposureTimeToShutter,
  formatShutter,
  measureSceneBrightness,
  isFlickerSafe,
  isShutterSupported,
  readExposureSupport,
} from "@/lib/cameraExposure";
import {
  DIAGNOSIS,
  DIAGNOSIS_ORDER,
  countDiagnoses,
  diagnoseFrame,
  topFailure,
} from "@/lib/frameDiagnosis";
import { combineSignalJudgement, measureLamps } from "@/lib/lampPosition";
import { LLM_PROVIDERS, useLlmProvider } from "@/lib/llmProvider";
import {
  DETECTION_THRESHOLD,
  MODEL_URL,
  createSignalDetector,
} from "@/lib/signalDetector";
import {
  FRAME_INTERVAL_MS,
  WINDOW_FRAMES,
  sanitizeTimelineInput,
  summarizeTimeline,
} from "@/lib/signalTimeline";
import {
  CAMERA_ZOOM_OPTIONS,
  YOLO_VIEW_OPTIONS,
  applyCameraZoom,
  chooseGuideOptics,
  getYoloView,
  readZoomSupport,
} from "@/lib/viewOptions";

const CAPTURE_WIDTH = 768;
const JPEG_QUALITY = 0.65;
const ANALYZE_INTERVAL_MS = 1000;
const MIN_FRAMES_FOR_ANALYSIS = WINDOW_FRAMES / 2;
const REPEAT_SPEECH_MS = 4000;
const EXPOSURE_POLL_MS = 500;
const EXPOSURE_HISTORY = 60;
const FRAME_LOG_LIMIT = 600;
const FRAME_SUMMARY_FRAMES = 100;
const FRAME_TABLE_ROWS = 50;

const stageStyle = {
  exposure: { bar: "bg-violet-500", text: "text-violet-700 dark:text-violet-300", label: "露光" },
  box: { bar: "bg-red-500", text: "text-red-700 dark:text-red-300", label: "信号の枠（YOLO）" },
  color: { bar: "bg-amber-500", text: "text-amber-700 dark:text-amber-300", label: "赤青の判定" },
  ok: { bar: "bg-emerald-500", text: "text-emerald-700 dark:text-emerald-300", label: "成功" },
  error: { bar: "bg-zinc-500", text: "text-zinc-600 dark:text-zinc-400", label: "エラー" },
};

const SIGNAL_LABELS = ["signal_blue", "signal_off", "signal_red"];
const CROSSWALK_LABEL = "pedestrian crossing";
const NEAR_MISS_SCORE = 0.1;

function summarizeYoloOutput(diagnostics) {
  if (!diagnostics) return {};
  const byName = Object.fromEntries(
    diagnostics.classes.map((item) => [item.name, item]),
  );
  const signals = SIGNAL_LABELS.map((name) => byName[name]).filter(Boolean);
  const bestSignal = signals.reduce(
    (best, item) => (!best || item.score > best.score ? item : best),
    null,
  );
  return {
    video_size: diagnostics.video,
    crop: diagnostics.crop
      ? {
          viewId: diagnostics.crop.viewId,
          zoom: diagnostics.crop.zoom,
          width: diagnostics.crop.width,
          height: diagnostics.crop.height,
        }
      : null,
    signal_scores: Object.fromEntries(
      signals.map((item) => [item.name, item.score]),
    ),
    best_signal: bestSignal
      ? {
          label: bestSignal.name,
          score: bestSignal.score,
          box: bestSignal.box
            ? {
                width: Math.round(bestSignal.box.width),
                height: Math.round(bestSignal.box.height),
              }
            : null,
        }
      : null,
    crosswalk_score: byName[CROSSWALK_LABEL]?.score ?? null,
  };
}

function median(values) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function YoloOutputSummary({ entries }) {
  const withOutput = entries.filter((entry) => entry.best_signal);
  if (withOutput.length === 0) return null;
  const scores = withOutput.map((entry) => entry.best_signal.score);
  const nearMiss = scores.filter(
    (score) => score >= NEAR_MISS_SCORE && score < DETECTION_THRESHOLD,
  ).length;
  const detected = scores.filter((score) => score >= DETECTION_THRESHOLD).length;
  const crosswalk = withOutput.filter(
    (entry) => (entry.crosswalk_score ?? 0) >= DETECTION_THRESHOLD,
  ).length;
  const latest = withOutput[0];
  const bestIndex = scores.indexOf(Math.max(...scores));
  const bestEntry = withOutput[bestIndex];

  return (
    <div className="grid gap-1 rounded-xl bg-zinc-100 p-3 text-sm dark:bg-zinc-900 sm:grid-cols-2">
      <p className="sm:col-span-2 font-medium">YOLO の生の出力（しきい値 {DETECTION_THRESHOLD} 未満も含む）</p>
      <p>
        カメラ映像の解像度:{" "}
        {latest.video_size
          ? `${latest.video_size.width}×${latest.video_size.height}`
          : "—"}
      </p>
      <p>
        YOLO への切り出し:{" "}
        {latest.crop
          ? `${getYoloView(latest.crop.viewId).label}（${latest.crop.width}×${latest.crop.height}）`
          : "—"}
      </p>
      <p>
        信号の最高確信度: 最大 {Math.max(...scores)} ／ 中央値 {median(scores)}
      </p>
      <p>
        最大のときの枠:{" "}
        {bestEntry.best_signal.box
          ? `${detectionLabel[bestEntry.best_signal.label]} ${bestEntry.best_signal.box.width}×${bestEntry.best_signal.box.height}`
          : "—"}
      </p>
      <p>
        検出（{DETECTION_THRESHOLD}以上）: {detected} ／ 惜しい（{NEAR_MISS_SCORE}〜
        {DETECTION_THRESHOLD}）: {nearMiss} ／ 全 {withOutput.length} フレーム
      </p>
      <p>
        横断歩道を検出（{DETECTION_THRESHOLD}以上）: {crosswalk} ／{" "}
        {withOutput.length} フレーム
      </p>
    </div>
  );
}

function formatLogTime(iso) {
  return iso.replace("T", " ").slice(11, 23);
}

function formatFrameJudgement(entry) {
  if (entry.state === null || entry.state === undefined) return "判定できず";
  if (entry.state === 0) return "消灯";
  return entry.color === "red" ? "赤点灯" : "青点灯";
}

function DiagnosisSummary({ entries }) {
  const codes = entries.map((entry) => entry.code);
  const counts = countDiagnoses(codes);
  const total = codes.length;
  const failure = topFailure(codes);
  const stageCounts = {};
  for (const code of DIAGNOSIS_ORDER) {
    const { stage } = DIAGNOSIS[code];
    stageCounts[stage] = (stageCounts[stage] ?? 0) + counts[code];
  }
  const percent = (count) => Math.round((count / Math.max(1, total)) * 100);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex h-6 w-full overflow-hidden rounded-lg bg-zinc-200 dark:bg-zinc-800">
        {DIAGNOSIS_ORDER.filter((code) => counts[code] > 0).map((code) => (
          <div
            key={code}
            title={`${DIAGNOSIS[code].label} ${counts[code]}`}
            className={`${stageStyle[DIAGNOSIS[code].stage].bar} border-r border-white/40`}
            style={{ width: `${(counts[code] / total) * 100}%` }}
          />
        ))}
      </div>
      <p className="text-sm">
        段階別:{" "}
        {["exposure", "box", "color", "ok", "error"]
          .filter((stage) => stageCounts[stage] > 0)
          .map((stage) => (
            <span key={stage} className={`mr-3 font-medium ${stageStyle[stage].text}`}>
              {stageStyle[stage].label} {percent(stageCounts[stage])}%
            </span>
          ))}
      </p>
      <p className="text-sm font-semibold">
        {failure
          ? `いちばん多い失敗: ${DIAGNOSIS[failure.code].label}（${failure.count}/${total} フレーム、${percent(failure.count)}%）`
          : "失敗はありません。"}
      </p>
      <ul className="grid gap-1 text-xs sm:grid-cols-2">
        {DIAGNOSIS_ORDER.filter((code) => counts[code] > 0).map((code) => (
          <li key={code} className="flex items-center gap-2">
            <span className={`h-3 w-3 rounded-sm ${stageStyle[DIAGNOSIS[code].stage].bar}`} />
            {DIAGNOSIS[code].label}: {counts[code]}（{percent(counts[code])}%）
          </li>
        ))}
      </ul>
    </div>
  );
}
function speakJapanese(text) {
  if (!text || typeof window === "undefined" || !window.speechSynthesis) {
    return;
  }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "ja-JP";
  utterance.rate = 1;
  const voice = window.speechSynthesis
    .getVoices()
    .find((item) => item.lang.startsWith("ja"));
  if (voice) utterance.voice = voice;
  window.speechSynthesis.speak(utterance);
}

function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function measuredIntervalMs(frames) {
  if (frames.length < 2) return FRAME_INTERVAL_MS;
  const span = frames[frames.length - 1].at - frames[0].at;
  return Math.round(span / (frames.length - 1));
}

function buildTimelineInput(frames) {
  return {
    raw: frames.map((frame) => frame.state),
    colors: frames.map((frame) => frame.color),
    interval_ms: measuredIntervalMs(frames),
  };
}

function formatEvalSeconds(seconds) {
  if (seconds == null || Number.isNaN(Number(seconds))) return "—";
  return Number(seconds).toFixed(1);
}

function frameReferenceEndS(frame, source) {
  if (!frame) return null;
  if (source === "video" && typeof frame.video_time === "number") {
    return frame.video_time;
  }
  if (typeof frame.session_ms === "number") {
    return frame.session_ms / 1000;
  }
  return null;
}

const evalActionStyle = {
  GO: "bg-emerald-800/90",
  STOP: "bg-red-800/90",
  WAIT: "bg-amber-700/90",
};

const actionLabel = {
  GO: "進む",
  STOP: "止まる",
  WAIT: "待つ",
};

const pedestrianSignalLabel = {
  steady: "点灯",
  blinking: "点滅",
  not_visible: "見えない",
  unknown: "不明",
};

const verdictLabel = {
  blinking: "点滅",
  steady: "点灯",
  off: "消灯",
  unknown: "不明",
};

const detectionLabel = {
  signal_blue: "青点灯",
  signal_red: "赤点灯",
  signal_off: "消灯",
};

const detectorStatusLabel = {
  idle: "未読み込み",
  loading: "読み込み中…",
  ready: "準備完了",
  error: "読み込み失敗",
};

const judgeMethodLabel = {
  yolo: "YOLO のクラス",
  position: "位置と明るさ",
  none: "検出なし",
};

const sceneLabel = {
  day: "昼",
  night: "夜",
};

const exposureModeLabel = {
  calibrate: "自動調整",
  manual: "手動",
  device: "端末おまかせ",
};

function shutterRangeText(range) {
  if (!range) return "—";
  return `${formatShutter(Math.round(10000 / range.max))}〜${formatShutter(
    Math.round(10000 / range.min),
  )}`;
}

function formatJudgement(judgement) {
  if (!judgement || judgement.state === null) return "判定できず";
  if (judgement.state === 0) return "消灯";
  return judgement.color === "red" ? "赤点灯" : "青点灯";
}

function formatStripeCount(count) {
  if (count === null || count === undefined) return "不明";
  return `約${count}本`;
}

function formatCountdown(result) {
  if (!result?.pedestrian_countdown_meter_present) {
    return "メーターなし";
  }
  const seconds = result.pedestrian_countdown_seconds_estimate;
  const coarse = result.pedestrian_countdown_estimate;
  if (seconds !== null && seconds !== undefined) {
    return `約${seconds}秒（${coarse}）`;
  }
  if (coarse && coarse !== "不明") {
    return `秒数不明（${coarse}）`;
  }
  return "メーターあり・残り不明";
}

const trackExposureModeLabel = {
  manual: "手動",
  continuous: "自動",
  "single-shot": "単発自動",
  none: "手動（自動露出オフ）",
};

function ExposureChart({ label, values, format }) {
  const present = values.filter((value) => value !== null);
  const latest = values.at(-1) ?? null;
  const min = present.length ? Math.min(...present) : null;
  const max = present.length ? Math.max(...present) : null;
  const span = max - min || 1;
  const step = 100 / Math.max(1, EXPOSURE_HISTORY - 1);
  const offset = EXPOSURE_HISTORY - values.length;
  const points = values
    .map((value, index) =>
      value === null
        ? null
        : `${(offset + index) * step},${max === min ? 20 : 36 - ((value - min) / span) * 32}`,
    )
    .filter(Boolean)
    .join(" ");

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2 text-sm">
        <span className="text-zinc-500">{label}</span>
        <span className="font-mono text-base font-semibold">
          {latest === null ? "—" : format(latest)}
        </span>
      </div>
      <svg
        viewBox="0 0 100 40"
        preserveAspectRatio="none"
        className="h-14 w-full rounded-lg bg-zinc-100 dark:bg-zinc-900"
      >
        {points ? (
          <polyline
            points={points}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
            className="text-sky-600 dark:text-sky-400"
          />
        ) : null}
      </svg>
      <p className="text-xs text-zinc-500">
        最小 {min === null ? "—" : format(min)} ／ 最大{" "}
        {max === null ? "—" : format(max)}
      </p>
    </div>
  );
}

function TimelineRow({ label, values }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-20 shrink-0 text-xs text-zinc-500">{label}</span>
      <div className="flex gap-0.5">
        {values.map((value, index) => (
          <span
            key={index}
            title={value === null ? "検出なし" : String(value)}
            className={`h-5 w-3 rounded-sm ${
              value === 1
                ? "bg-amber-400"
                : value === 0
                  ? "bg-zinc-700"
                  : "border border-dashed border-zinc-400"
            }`}
          />
        ))}
      </div>
    </div>
  );
}

export default function TestPage() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const cameraStreamRef = useRef(null);
  const videoObjectUrlRef = useRef(null);
  const runningRef = useRef(false);
  const analyzingRef = useRef(false);
  const detectingRef = useRef(false);
  const detectorRef = useRef(null);
  const framesRef = useRef([]);
  const frameTimerRef = useRef(null);
  const analyzeTimerRef = useRef(null);
  const lastSpeechRef = useRef(null);
  const appliedExposureRef = useRef(null);
  const calibratingRef = useRef(false);
  const sessionStartedAtRef = useRef(null);
  const preparingRef = useRef(false);
  const frameLogIdRef = useRef(0);

  const [source, setSource] = useState("camera");
  const [videoName, setVideoName] = useState("");
  const [running, setRunning] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState("");
  const [lastResult, setLastResult] = useState(null);
  const [evalGuide, setEvalGuide] = useState(null);
  const [sessionElapsedS, setSessionElapsedS] = useState(null);
  const [liveYoloMs, setLiveYoloMs] = useState(null);
  const [logs, setLogs] = useState([]);
  const [detectorStatus, setDetectorStatus] = useState("idle");
  const [detectorBackend, setDetectorBackend] = useState("");
  const [latestDetection, setLatestDetection] = useState(null);
  const [liveTimeline, setLiveTimeline] = useState(null);
  const [exposureSupport, setExposureSupport] = useState(null);
  const [exposureMode, setExposureMode] = useState("calibrate");
  const [calibrationScene, setCalibrationScene] = useState("auto");
  const [manualCheck, setManualCheck] = useState(null);
  const [frameLog, setFrameLog] = useState([]);
  const liveExposureRef = useRef(null);
  const [yoloViewId, setYoloViewId] = useState("full");
  const [cameraZoomTarget, setCameraZoomTarget] = useState(1);
  const [zoomSupport, setZoomSupport] = useState(null);
  const [appliedZoom, setAppliedZoom] = useState(null);
  const [videoSize, setVideoSize] = useState(null);
  const yoloViewIdRef = useRef(yoloViewId);

  useEffect(() => {
    yoloViewIdRef.current = yoloViewId;
  }, [yoloViewId]);
  const [manualShutter, setManualShutter] = useState(100);
  const [manualIso, setManualIso] = useState(null);
  const [appliedExposure, setAppliedExposure] = useState(null);
  const [calibration, setCalibration] = useState({
    status: "idle",
    steps: [],
    message: "",
  });
  const { provider, providerRef, setProvider, available } = useLlmProvider();
  const [exposureHistory, setExposureHistory] = useState([]);
  const liveExposure = exposureHistory.at(-1) ?? null;

  const updateAppliedExposure = useCallback((value) => {
    appliedExposureRef.current = value;
    setAppliedExposure(value);
  }, []);

  const stopCamera = useCallback(() => {
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setExposureSupport(null);
    setExposureHistory([]);
    liveExposureRef.current = null;
    setManualCheck(null);
    setZoomSupport(null);
    setAppliedZoom(null);
    setVideoSize(null);
    updateAppliedExposure(null);
  }, [updateAppliedExposure]);

  useEffect(() => {
    if (!exposureSupport) return undefined;
    const timer = setInterval(() => {
      const settings = cameraStreamRef.current?.getVideoTracks()[0]?.getSettings();
      if (!settings) return;
      const sample = {
        mode: settings.exposureMode ?? null,
        shutter: exposureTimeToShutter(settings.exposureTime),
        iso: settings.iso ?? null,
      };
      liveExposureRef.current = sample;
      setExposureHistory((current) =>
        [...current, sample].slice(-EXPOSURE_HISTORY),
      );
    }, EXPOSURE_POLL_MS);
    return () => clearInterval(timer);
  }, [exposureSupport]);

  const stopLoop = useCallback(() => {
    runningRef.current = false;
    preparingRef.current = false;
    setRunning(false);
    setPreparing(false);
    if (frameTimerRef.current) {
      clearInterval(frameTimerRef.current);
      frameTimerRef.current = null;
    }
    if (analyzeTimerRef.current) {
      clearInterval(analyzeTimerRef.current);
      analyzeTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    const onVoices = () => window.speechSynthesis.getVoices();
    window.speechSynthesis?.addEventListener("voiceschanged", onVoices);
    return () => {
      window.speechSynthesis?.removeEventListener("voiceschanged", onVoices);
      stopLoop();
      stopCamera();
      detectorRef.current?.release();
      detectorRef.current = null;
      if (videoObjectUrlRef.current) {
        URL.revokeObjectURL(videoObjectUrlRef.current);
      }
      window.speechSynthesis?.cancel();
    };
  }, [stopCamera, stopLoop]);

  const announce = useCallback((key, text) => {
    const last = lastSpeechRef.current;
    const now = Date.now();
    const changed = !last || last.key !== key;
    const idle =
      !window.speechSynthesis?.speaking &&
      now - (last?.at ?? 0) >= REPEAT_SPEECH_MS;
    if (!changed && !idle) return;
    speakJapanese(text);
    lastSpeechRef.current = { key, at: now };
  }, []);

  const captureFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) {
      throw new Error("映像の準備ができていません。");
    }

    const scale = Math.min(1, CAPTURE_WIDTH / video.videoWidth || 1);
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(video, 0, 0, width, height);
    return canvas.toDataURL("image/jpeg", JPEG_QUALITY);
  }, []);

  const ensureDetector = useCallback(async () => {
    if (detectorRef.current) return detectorRef.current;
    setDetectorStatus("loading");
    try {
      const detector = await createSignalDetector();
      detectorRef.current = detector;
      setDetectorBackend(detector.backend);
      setDetectorStatus("ready");
      return detector;
    } catch (caught) {
      setDetectorStatus("error");
      throw caught;
    }
  }, []);

  const sampleFrame = useCallback(async () => {
    const video = videoRef.current;
    const detection = await detectorRef.current.detect(video, {
      viewId: yoloViewIdRef.current,
    });
    const measurement = measureLamps(video, detection.box);
    const judgement = combineSignalJudgement(detection, measurement);
    return { detection, measurement, position: judgement.position, judgement };
  }, []);

  const detectTick = useCallback(async () => {
    if (!runningRef.current || detectingRef.current) return;
    const video = videoRef.current;
    const detector = detectorRef.current;
    if (!video || !detector || video.readyState < 2) return;

    if (source === "video" && video.ended) {
      stopLoop();
      speakJapanese("動画が終了しました。");
      return;
    }

    detectingRef.current = true;
    const live = source === "camera" ? liveExposureRef.current : null;
    const exposure = source === "camera" ? appliedExposureRef.current : null;
    try {
      const yoloStarted = performance.now();
      const sample = await sampleFrame();
      const yoloMs = Math.round(performance.now() - yoloStarted);
      const capturedAt = performance.now();
      const sessionMs =
        sessionStartedAtRef.current == null
          ? null
          : capturedAt - sessionStartedAtRef.current;
      const brightness = measureSceneBrightness(video);
      const { code, clipped } = diagnoseFrame({ ...sample, exposure, brightness });
      const { detection, measurement, judgement } = sample;
      setLiveYoloMs(yoloMs);
      if (sessionMs != null) setSessionElapsedS(sessionMs / 1000);
      const frameEntry = {
        id: (frameLogIdRef.current += 1),
        time: new Date().toISOString(),
        source,
        code,
        clipped,
        session_ms: sessionMs == null ? null : Math.round(sessionMs),
        video_time:
          source === "video" ? Number(video.currentTime.toFixed(3)) : null,
        yolo_ms: yoloMs,
        exposure_mode: live?.mode ?? null,
        shutter: live?.shutter ?? exposure?.shutter ?? null,
        iso: live?.iso ?? exposure?.iso ?? null,
        exposure_matched: exposure?.matched ?? null,
        brightness,
        yolo_label: detection.label,
        yolo_score: detection.score,
        box: detection.box
          ? {
              width: Math.round(detection.box.width),
              height: Math.round(detection.box.height),
            }
          : null,
        top_level: measurement?.top_level ?? null,
        bottom_level: measurement?.bottom_level ?? null,
        contrast: measurement?.contrast ?? null,
        clipped_ratio: measurement?.clipped_ratio ?? null,
        method: judgement.method,
        state: judgement.state,
        color: judgement.color,
        ...summarizeYoloOutput(detection.diagnostics),
      };
      setFrameLog((current) =>
        [frameEntry, ...current].slice(0, FRAME_LOG_LIMIT),
      );
      const frames = [
        ...framesRef.current,
        {
          state: sample.judgement.state,
          color: sample.judgement.color,
          at: capturedAt,
          session_ms: sessionMs,
          video_time:
            source === "video" ? Number(video.currentTime.toFixed(3)) : null,
          yolo_ms: yoloMs,
        },
      ].slice(-WINDOW_FRAMES);
      framesRef.current = frames;
      setLatestDetection(sample);
      const input = sanitizeTimelineInput(buildTimelineInput(frames));
      setLiveTimeline(input ? summarizeTimeline(input) : null);
    } catch (caught) {
      const message =
        caught instanceof Error ? caught.message : "YOLO の判定に失敗しました。";
      setError(message);
      const frameEntry = {
        id: (frameLogIdRef.current += 1),
        time: new Date().toISOString(),
        source,
        code: "error",
        error: message,
        shutter: live?.shutter ?? exposure?.shutter ?? null,
        iso: live?.iso ?? exposure?.iso ?? null,
      };
      setFrameLog((current) =>
        [frameEntry, ...current].slice(0, FRAME_LOG_LIMIT),
      );
    } finally {
      detectingRef.current = false;
    }
  }, [sampleFrame, source, stopLoop]);

  const analyze = useCallback(async () => {
    if (!runningRef.current || analyzingRef.current) return;
    if (framesRef.current.length < MIN_FRAMES_FOR_ANALYSIS) return;

    analyzingRef.current = true;
    setAnalyzing(true);
    const started = performance.now();
    const windowFrames = framesRef.current;
    const endFrame = windowFrames[windowFrames.length - 1];
    const referenceEndS = frameReferenceEndS(endFrame, source);
    const yoloDelayMs =
      typeof endFrame?.yolo_ms === "number" ? endFrame.yolo_ms : null;
    const timelineInput = buildTimelineInput(windowFrames);
    const cameraExposure = appliedExposureRef.current;
    const evalMeta = {
      reference_end_s: referenceEndS,
      reference_source: source === "video" ? "video_time" : "session",
      yolo_delay_ms: yoloDelayMs,
    };

    try {
      const images = [captureFrame()];
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: providerRef.current,
          images,
          signal_timeline: timelineInput,
          camera_exposure: cameraExposure,
        }),
      });
      const payload = await response.json();
      const latencyMs = Math.round(performance.now() - started);

      if (!response.ok) {
        throw new Error(payload.error || "解析に失敗しました。");
      }

      setLastResult({ ...payload, latencyMs, ...evalMeta });
      setEvalGuide({
        message: payload.result.voice_message,
        action: payload.result.recommended_action,
        referenceEndS,
        yoloDelayMs,
      });
      announce(
        `${payload.result.recommended_action}/${payload.result.pedestrian_signal_display}`,
        payload.result.voice_message,
      );

      setLogs((current) => [
        {
          timestamp: new Date().toISOString(),
          source,
          ...evalMeta,
          latency_ms: latencyMs,
          server_latency_ms: payload.server_latency_ms,
          provider: payload.provider,
          model: payload.model,
          usage: payload.usage,
          cost_usd_estimate: payload.cost_usd_estimate,
          signal_timeline: payload.signal_timeline,
          camera_exposure: payload.camera_exposure,
          result: payload.result,
          video_name: source === "video" ? videoName : null,
        },
        ...current,
      ]);
    } catch (caught) {
      const latencyMs = Math.round(performance.now() - started);
      const message = caught instanceof Error ? caught.message : "不明なエラー";
      setError(message);
      setEvalGuide({
        message: "判定に失敗しました。止まってください。",
        action: "STOP",
        referenceEndS,
        yoloDelayMs,
      });
      announce("error", "判定に失敗しました。止まってください。");
      setLogs((current) => [
        {
          timestamp: new Date().toISOString(),
          source,
          ...evalMeta,
          latency_ms: latencyMs,
          signal_timeline: timelineInput,
          camera_exposure: cameraExposure,
          error: message,
          video_name: source === "video" ? videoName : null,
        },
        ...current,
      ]);
    } finally {
      analyzingRef.current = false;
      setAnalyzing(false);
    }
  }, [announce, captureFrame, providerRef, source, videoName]);

  const startCamera = useCallback(async () => {
    stopCamera();
    // 中央切り出しでは元解像度が高いほど YOLO に渡す実効解像度が上がる
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
    });
    cameraStreamRef.current = stream;
    const video = videoRef.current;
    video.srcObject = stream;
    await video.play();
    setVideoSize({
      width: video.videoWidth,
      height: video.videoHeight,
    });

    const track = stream.getVideoTracks()[0];
    const support = readExposureSupport(track);
    setExposureSupport(support);
    setManualIso(support.iso?.min ?? null);
    if (!support.manualExposure) setExposureMode("device");

    // 案内と同じ方針: ズーム対応ならカメラズーム＋全体、非対応なら中央×2（併用しない）
    const optics = await chooseGuideOptics(track);
    setZoomSupport(optics.zoomSupport);
    setAppliedZoom(optics.cameraZoom);
    setCameraZoomTarget(optics.cameraZoom > 1 ? optics.cameraZoom : 1);
    setYoloViewId(optics.viewId);
    yoloViewIdRef.current = optics.viewId;
    return optics;
  }, [stopCamera]);

  const applyGuideOptics = useCallback(async () => {
    const track = cameraStreamRef.current?.getVideoTracks()[0];
    if (!track) {
      setError("先にカメラを起動してください。");
      return;
    }
    const optics = await chooseGuideOptics(track);
    setZoomSupport(optics.zoomSupport);
    setAppliedZoom(optics.cameraZoom);
    setCameraZoomTarget(optics.cameraZoom > 1 ? optics.cameraZoom : 1);
    setYoloViewId(optics.viewId);
    yoloViewIdRef.current = optics.viewId;
    setError("");
  }, []);

  const applyZoomSetting = useCallback(async (value) => {
    setCameraZoomTarget(value);
    const track = cameraStreamRef.current?.getVideoTracks()[0];
    if (!track) {
      setAppliedZoom(null);
      return;
    }
    const support = readZoomSupport(track);
    setZoomSupport(support);
    if (!support.supported) {
      setAppliedZoom(null);
      setError(
        "この端末のカメラはズームに対応していません。中央切り出しを試してください。",
      );
      return;
    }
    // ズームを使うときは切り出しを外し、手ブレに弱い併用を避ける
    if (value > 1) setYoloViewId("full");
    const result = await applyCameraZoom(track, support, value);
    if (!result.applied) {
      setError(result.reason || "ズームを設定できません。");
      return;
    }
    setError("");
    setAppliedZoom(result.zoom);
    setZoomSupport(readZoomSupport(track));
  }, []);

  const runCalibration = useCallback(async () => {
    if (calibratingRef.current) return null;
    const track = cameraStreamRef.current?.getVideoTracks()[0];
    const support = track ? readExposureSupport(track) : null;
    if (!track || !support?.manualExposure) {
      throw new Error("この端末のカメラは露光時間の手動設定に対応していません。");
    }
    await ensureDetector();

    calibratingRef.current = true;
    setCalibration({ status: "running", steps: [], message: "" });
    try {
      const result = await calibrateForScene({
        scene: calibrationScene,
        video: videoRef.current,
        track,
        support,
        sampleFrame,
        onStep: (step) =>
          setCalibration((current) => ({
            ...current,
            steps: [...current.steps, step],
          })),
      });
      if (result.applied) updateAppliedExposure(result.applied);
      const night = result.scene === "night";
      const setting = `${formatShutter(result.applied?.shutter)}・ISO ${result.applied?.iso ?? "—"}`;
      const outcome = result.ok
        ? `${setting} で灯火を判定できました。`
        : result.reason === "no_signal"
          ? night
            ? "どの ISO でも歩行者信号を検出できませんでした。端末おまかせに戻しました。"
            : "歩行者信号が映っていないため調整できませんでした。1/100秒に戻しました。"
          : `どの設定でも判定が安定しませんでした。いちばん良かった ${setting} にしました。`;
      const sceneText =
        result.brightness === null
          ? `${sceneLabel[result.scene]}用の調整（手動指定）`
          : `明るさ ${result.brightness}（${NIGHT_SCENE_LEVEL} 未満で夜）→ ${sceneLabel[result.scene]}用の調整`;
      const unapplied = result.steps.filter((step) => !step.matched).length;
      const applyWarning =
        unapplied > 0
          ? ` ⚠ ${result.steps.length}段階中 ${unapplied}段階で露光の設定がカメラに反映されていません。この調整結果は当てになりません。`
          : "";
      setCalibration((current) => ({
        ...current,
        status: result.ok && unapplied === 0 ? "done" : "failed",
        message: `${sceneText}。${outcome}${applyWarning}`,
      }));
      return result;
    } finally {
      calibratingRef.current = false;
    }
  }, [calibrationScene, ensureDetector, sampleFrame, updateAppliedExposure]);

  const applyExposureSettings = useCallback(
    async (mode) => {
      const track = cameraStreamRef.current?.getVideoTracks()[0];
      if (!track) throw new Error("先にカメラを起動してください。");
      const support = readExposureSupport(track);
      if (mode !== "manual") setManualCheck(null);
      if (mode === "calibrate") {
        await runCalibration();
      } else if (mode === "manual") {
        const requested = {
          shutter: manualShutter,
          iso: support.iso ? manualIso : null,
        };
        setManualCheck({ status: "applying", requested });
        try {
          const applied = await applyManualExposure(track, support, requested);
          updateAppliedExposure(applied);
          setManualCheck({
            status: applied.matched ? "applied" : "mismatch",
            requested,
            sent: applied.requested,
            actual: applied.actual,
            errors: applied.errors,
            at: new Date().toLocaleTimeString("ja-JP"),
          });
        } catch (caught) {
          setManualCheck({ status: "error", requested });
          throw caught;
        }
      } else {
        updateAppliedExposure(await applyDeviceExposure(track, support));
      }
      setExposureSupport(readExposureSupport(track));
    },
    [manualIso, manualShutter, runCalibration, updateAppliedExposure],
  );

  const onVideoFile = useCallback(
    async (event) => {
      const file = event.target.files?.[0];
      if (!file) return;

      stopLoop();
      stopCamera();
      if (videoObjectUrlRef.current) {
        URL.revokeObjectURL(videoObjectUrlRef.current);
      }

      const url = URL.createObjectURL(file);
      videoObjectUrlRef.current = url;
      setVideoName(file.name);
      setSource("video");

      const video = videoRef.current;
      video.srcObject = null;
      video.src = url;
      video.muted = true;
      await video.play().catch(() => {});
      if (video.videoWidth && video.videoHeight) {
        setVideoSize({ width: video.videoWidth, height: video.videoHeight });
      }
    },
    [stopCamera, stopLoop],
  );

  const switchToCamera = useCallback(async () => {
    stopLoop();
    setSource("camera");
    setVideoName("");
    const video = videoRef.current;
    video.removeAttribute("src");
    video.load();
    try {
      await startCamera();
      setError("");
    } catch {
      setError("カメラを利用できません。ブラウザの許可を確認してください。");
    }
  }, [startCamera, stopLoop]);

  const beginRunning = useCallback(
    (announceText) => {
      framesRef.current = [];
      setLatestDetection(null);
      setLiveTimeline(null);
      setEvalGuide(null);
      setLastResult(null);
      setLiveYoloMs(null);
      setSessionElapsedS(0);
      sessionStartedAtRef.current = performance.now();
      speakJapanese(announceText);
      lastSpeechRef.current = { key: "start", at: Date.now() };

      runningRef.current = true;
      setRunning(true);
      frameTimerRef.current = setInterval(detectTick, FRAME_INTERVAL_MS);
      analyzeTimerRef.current = setInterval(analyze, ANALYZE_INTERVAL_MS);
    },
    [analyze, detectTick],
  );

  const startExperiment = useCallback(async () => {
    setError("");
    window.speechSynthesis?.getVoices();

    try {
      if (source === "camera" && !cameraStreamRef.current) {
        await startCamera();
      }
      const video = videoRef.current;
      if (source === "video") {
        if (!video.src) {
          throw new Error("先に動画ファイルを選んでください。");
        }
        video.muted = true;
        await video.play();
      }
      await ensureDetector();
      if (source === "camera") {
        const track = cameraStreamRef.current?.getVideoTracks()[0];
        const mode = readExposureSupport(track).manualExposure
          ? exposureMode
          : "device";
        if (mode === "calibrate") speakJapanese("露光を調整しています。");
        await applyExposureSettings(mode);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "開始できません。");
      return;
    }

    beginRunning("実験を開始します。");
  }, [
    applyExposureSettings,
    beginRunning,
    ensureDetector,
    exposureMode,
    source,
    startCamera,
  ]);

  // 案内ページ（/gpt・/gemini）と同じ手順: 選んだモデル → 自動ズーム → 自動露光 → 判定開始
  const startAsGuideUser = useCallback(async (nextProvider) => {
    if (preparingRef.current || runningRef.current) return;
    const selected = LLM_PROVIDERS.find((item) => item.id === nextProvider);
    if (!selected) return;
    if (available && !available[selected.id]) return;
    setProvider(selected.id);
    setError("");
    preparingRef.current = true;
    setPreparing(true);
    window.speechSynthesis?.getVoices();
    speakJapanese(
      `${selected.label}で準備しています。案内と同じ自動ズームと露光調整を行います。`,
    );

    try {
      stopLoop();
      preparingRef.current = true;
      setPreparing(true);

      if (videoObjectUrlRef.current) {
        URL.revokeObjectURL(videoObjectUrlRef.current);
        videoObjectUrlRef.current = null;
      }
      setVideoName("");
      setSource("camera");
      const video = videoRef.current;
      video.removeAttribute("src");
      video.load();

      const optics = await startCamera();
      if (!preparingRef.current) return;

      await ensureDetector();
      if (!preparingRef.current) return;

      setExposureMode("calibrate");
      setCalibrationScene("auto");

      const track = cameraStreamRef.current?.getVideoTracks()[0];
      const support = track ? readExposureSupport(track) : null;
      if (support?.manualExposure) {
        speakJapanese("露光を調整しています。");
        const result = await calibrateForScene({
          track,
          support,
          video: videoRef.current,
          sampleFrame,
          isCancelled: () => !preparingRef.current,
        });
        if (!preparingRef.current) return;
        if (result.applied) updateAppliedExposure(result.applied);
        setCalibration({
          status: result.ok ? "done" : "failed",
          steps: result.steps ?? [],
          message: result.ok
            ? "案内と同じ自動露光調整が完了しました。"
            : "自動露光調整が完了しましたが、判定が不安定な可能性があります。",
        });
      } else if (track && support) {
        updateAppliedExposure(await applyDeviceExposure(track, support));
      }

      if (!preparingRef.current) return;
      beginRunning(
        `${selected.label}で、案内と同じ手順で開始します。${optics?.label ?? "標準"}で信号を見ます。`,
      );
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "案内と同じ手順で開始できません。",
      );
    } finally {
      preparingRef.current = false;
      setPreparing(false);
    }
  }, [
    available,
    beginRunning,
    ensureDetector,
    sampleFrame,
    setProvider,
    startCamera,
    stopLoop,
    updateAppliedExposure,
  ]);

  const resultTimeline = lastResult?.signal_timeline;
  const manualPending =
    exposureMode === "manual" &&
    Boolean(exposureSupport?.manualExposure) &&
    (!manualCheck ||
      manualCheck.requested.shutter !== manualShutter ||
      (Boolean(exposureSupport.iso) && manualCheck.requested.iso !== manualIso));
  const formatExposurePair = (value) =>
    `${formatShutter(value?.shutter)}・ISO ${value?.iso ?? "—"}`;
  const guideStartBusy =
    running ||
    preparing ||
    detectorStatus === "loading" ||
    calibration.status === "running";
  const guideStartLabel = (item) => {
    if (available && !available[item.id]) return `${item.label}（キー未設定）`;
    if (preparing && provider === item.id) return "準備中…";
    if (running && provider === item.id) return "実行中…";
    return `${item.label}で案内と同じ手順で開始`;
  };

  return (
    <div className="min-h-full bg-zinc-50 text-zinc-950 dark:bg-black dark:text-zinc-50">
      <main className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-4 py-6 sm:px-6">
        <header className="flex flex-col gap-2">
          <p className="text-sm font-medium text-zinc-500">実験3</p>
          <h1 className="text-2xl font-semibold tracking-tight">
            横断歩道ナビゲーション実験
          </h1>
          <p className="max-w-2xl text-sm leading-6 text-zinc-600 dark:text-zinc-400">
            上の映像枠は評価録画用です。カメラ映像・案内文・参照終端時刻（窓の終端）・YOLO遅延が同時に見えます。
            「GPTで案内と同じ手順で開始」「Geminiで案内と同じ手順で開始」は、それぞれの案内ページと同じ自動ズームと自動露光で、押したモデルで解析します。下の詳細操作は画面外にスクロールして構いません。
          </p>
        </header>

        <section className="flex flex-col gap-3 rounded-2xl border-2 border-zinc-900 bg-zinc-950 p-3 text-white dark:border-zinc-100">
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <h2 className="text-sm font-semibold tracking-wide">評価録画用ビュー</h2>
            <div className="flex flex-wrap gap-2">
              {LLM_PROVIDERS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => startAsGuideUser(item.id)}
                  disabled={guideStartBusy || Boolean(available && !available[item.id])}
                  className="rounded-lg bg-yellow-400 px-4 py-2 text-sm font-bold text-black disabled:opacity-50"
                >
                  {guideStartLabel(item)}
                </button>
              ))}
              <button
                type="button"
                onClick={() => {
                  stopLoop();
                  videoRef.current?.pause();
                  window.speechSynthesis?.cancel();
                }}
                disabled={!running && !preparing}
                className="rounded-lg border border-white/40 px-4 py-2 text-sm disabled:opacity-50"
              >
                停止
              </button>
            </div>
          </div>
          <div className="overflow-hidden rounded-xl bg-black">
            <video
              ref={videoRef}
              className="aspect-[3/4] max-h-[58vh] w-full bg-black object-cover sm:aspect-video sm:max-h-[min(58vh,480px)] sm:object-contain"
              playsInline
              muted
              controls={source === "video"}
            />
            <canvas ref={canvasRef} className="hidden" />
          </div>
          <div className="flex flex-col gap-2">
            <p
              className={`rounded-xl px-3 py-3 text-center text-2xl font-bold leading-snug sm:text-3xl ${
                evalGuide
                  ? evalActionStyle[evalGuide.action] ?? "bg-zinc-800"
                  : "bg-zinc-800"
              }`}
            >
              {evalGuide?.message ||
                (preparing
                  ? "準備中（案内と同じ自動調整）…"
                  : running
                    ? "案内を待っています…"
                    : "「GPTで案内と同じ手順で開始」か「Geminiで案内と同じ手順で開始」を押すと評価録画できます")}
            </p>
            <div className="grid grid-cols-2 gap-2 font-mono text-center text-sm sm:text-base">
              <div className="rounded-md bg-zinc-800 px-2 py-2">
                <p className="text-[11px] tracking-wider text-white/70">
                  参照（窓の終端）
                </p>
                <p className="text-xl font-semibold sm:text-2xl">
                  t={formatEvalSeconds(evalGuide?.referenceEndS)}s
                </p>
              </div>
              <div className="rounded-md bg-zinc-800 px-2 py-2">
                <p className="text-[11px] tracking-wider text-white/70">
                  YOLO遅延
                </p>
                <p className="text-xl font-semibold sm:text-2xl">
                  {evalGuide?.yoloDelayMs == null
                    ? "—"
                    : `${(evalGuide.yoloDelayMs / 1000).toFixed(2)}s`}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-zinc-300">
              <span>経過 t={formatEvalSeconds(sessionElapsedS)}s</span>
              <span>
                {liveYoloMs != null ? `直近YOLO ${liveYoloMs} ms` : "直近YOLO —"}
              </span>
              {source === "camera" && liveExposure ? (
                <span
                  className={
                    liveExposure.shutter && !isFlickerSafe(liveExposure.shutter)
                      ? "text-amber-300"
                      : ""
                  }
                >
                  SS {formatShutter(liveExposure.shutter)} / ISO{" "}
                  {liveExposure.iso ?? "—"}
                  {appliedZoom && appliedZoom !== 1
                    ? ` / ${Number(appliedZoom).toFixed(2)}×`
                    : ""}
                </span>
              ) : yoloViewId !== "full" ? (
                <span>YOLO {getYoloView(yoloViewId).label}</span>
              ) : null}
            </div>
          </div>
          <p className="px-1 text-xs leading-5 text-zinc-300">
            映像には文字を重ねていません。内容正答率は下の案内文を「参照 t」の映像と比べます（次の案内まで同じ参照で評価）。遅延は YOLO遅延（窓終端フレームの推論時間）です。
          </p>
        </section>

        <section className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          <div className="flex flex-col gap-4">
            {source === "camera" && exposureHistory.length > 0 ? (
              <div className="rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
                <h2 className="text-sm font-medium">
                  カメラの実際の露光（直近
                  {(EXPOSURE_HISTORY * EXPOSURE_POLL_MS) / 1000}秒）
                </h2>
                <div className="mt-2 grid gap-4 sm:grid-cols-2">
                  <ExposureChart
                    label="シャッタースピード（上ほど短い）"
                    values={exposureHistory.map((sample) => sample.shutter)}
                    format={formatShutter}
                  />
                  <ExposureChart
                    label="ISO 感度"
                    values={exposureHistory.map((sample) => sample.iso)}
                    format={(iso) => `ISO ${iso}`}
                  />
                </div>
                <p className="mt-2 text-xs text-zinc-500">
                  {EXPOSURE_POLL_MS} ms ごとにカメラから読み取った値です。1/120秒より短いシャッターは橙色で表示します。
                </p>
              </div>
            ) : (
              <div className="rounded-2xl border border-dashed border-zinc-300 p-4 text-sm text-zinc-500 dark:border-zinc-700">
                詳細診断・手動調整は右側と下にあります。評価撮影時は上の録画用ビューだけが画面に入れば十分です。
              </div>
            )}
          </div>

          <div className="flex flex-col gap-4 rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
            <fieldset className="flex flex-col gap-2">
              <legend className="text-sm font-medium">入力</legend>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  className={`rounded-full px-4 py-2 text-sm ${
                    source === "camera"
                      ? "bg-zinc-950 text-white dark:bg-white dark:text-black"
                      : "border border-zinc-300 dark:border-zinc-700"
                  }`}
                  onClick={switchToCamera}
                >
                  ライブカメラ
                </button>
                <label className="cursor-pointer rounded-full border border-zinc-300 px-4 py-2 text-sm dark:border-zinc-700">
                  動画を選ぶ
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={onVideoFile}
                  />
                </label>
              </div>
              {videoName ? (
                <p className="text-xs text-zinc-500">{videoName}</p>
              ) : null}
            </fieldset>

            <fieldset className="flex flex-col gap-2">
              <legend className="text-sm font-medium">AI モデル</legend>
              <div className="flex flex-wrap gap-2">
                {LLM_PROVIDERS.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={provider === item.id}
                    className={`rounded-full px-4 py-2 text-sm ${
                      provider === item.id
                        ? "bg-zinc-950 text-white dark:bg-white dark:text-black"
                        : "border border-zinc-300 dark:border-zinc-700"
                    }`}
                    onClick={() => setProvider(item.id)}
                  >
                    {item.label}
                    {available && !available[item.id] ? "（キー未設定）" : ""}
                  </button>
                ))}
              </div>
              <p className="text-xs text-zinc-500">
                実行中に切り替えると次の解析から反映されます。実際の案内ページは /gpt と /gemini に分かれていて、ここでの選択には影響されません。
              </p>
            </fieldset>

            <div className="flex flex-col gap-2 text-sm">
              <p className="font-medium">YOLO 信号判定</p>
              <p className="text-zinc-600 dark:text-zinc-400">
                モデル: {detectorStatusLabel[detectorStatus]}
                {detectorBackend ? `（${detectorBackend}）` : ""}
              </p>
              <p className="text-zinc-600 dark:text-zinc-400">
                判定間隔: {FRAME_INTERVAL_MS} ms 固定 ／ 実測{" "}
                {liveTimeline ? `${liveTimeline.interval_ms} ms` : "—"}
              </p>
              {liveTimeline && liveTimeline.interval_ms > FRAME_INTERVAL_MS * 1.3 ? (
                <p className="text-xs text-amber-700 dark:text-amber-400">
                  推論が間に合っていません。点滅判定の精度が下がります。
                </p>
              ) : null}

              <button
                type="button"
                className="self-start rounded-full border border-zinc-300 px-3 py-1.5 text-xs dark:border-zinc-700 disabled:opacity-50"
                disabled={source !== "camera" || !videoSize}
                onClick={() =>
                  applyGuideOptics().catch((caught) =>
                    setError(
                      caught instanceof Error
                        ? caught.message
                        : "案内用の設定を適用できません。",
                    ),
                  )
                }
              >
                案内と同じ設定を適用
              </button>
              <p className="text-xs text-zinc-500">
                案内ページは、カメラズーム対応ならズーム＋全体、非対応なら中央×2です。ズームと切り出しは併用しません。
              </p>

              <fieldset className="flex flex-col gap-1">
                <legend className="text-zinc-600 dark:text-zinc-400">
                  YOLO への切り出し（ソフトズーム）
                </legend>
                <div className="flex flex-wrap gap-2">
                  {YOLO_VIEW_OPTIONS.map((option) => (
                    <button
                      key={option.id}
                      type="button"
                      aria-pressed={yoloViewId === option.id}
                      className={`rounded-full px-3 py-1.5 text-xs ${
                        yoloViewId === option.id
                          ? "bg-zinc-950 text-white dark:bg-white dark:text-black"
                          : "border border-zinc-300 dark:border-zinc-700"
                      }`}
                      onClick={() => {
                        setYoloViewId(option.id);
                        // 切り出しを使うときはズームを外し、手ブレに弱い併用を避ける
                        if (option.id !== "full" && (appliedZoom ?? 1) > 1) {
                          applyZoomSetting(1).catch(() => {});
                        }
                      }}
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-zinc-500">
                  {getYoloView(yoloViewId).description}
                  。実行中でも次のフレームから反映されます。映像の破線が YOLO
                  に渡す範囲です。
                </p>
              </fieldset>

              <fieldset className="flex flex-col gap-1">
                <legend className="text-zinc-600 dark:text-zinc-400">
                  カメラズーム
                </legend>
                <div className="flex flex-wrap gap-2">
                  {CAMERA_ZOOM_OPTIONS.map((option) => (
                    <button
                      key={option.id}
                      type="button"
                      aria-pressed={
                        Math.abs((cameraZoomTarget || 1) - option.value) < 0.05
                      }
                      disabled={source !== "camera"}
                      className={`rounded-full px-3 py-1.5 text-xs disabled:opacity-50 ${
                        Math.abs((cameraZoomTarget || 1) - option.value) < 0.05
                          ? "bg-zinc-950 text-white dark:bg-white dark:text-black"
                          : "border border-zinc-300 dark:border-zinc-700"
                      }`}
                      onClick={() =>
                        applyZoomSetting(option.value).catch((caught) =>
                          setError(
                            caught instanceof Error
                              ? caught.message
                              : "ズームを設定できません。",
                          ),
                        )
                      }
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-zinc-500">
                  {zoomSupport?.supported
                    ? `対応 ${zoomSupport.min}〜${zoomSupport.max}（現在 ${appliedZoom ?? "—"}）。ズーム時は切り出しを「全体」に戻します。`
                    : source === "camera"
                      ? "この端末はカメラズーム非対応です。案内では中央×2を使います。"
                      : "カメラ起動後に対応状況を表示します。"}
                </p>
              </fieldset>
            </div>

            <fieldset className="flex flex-col gap-2 text-sm">
              <legend className="font-medium">露光設定（Android）</legend>
              {source !== "camera" ? (
                <p className="text-zinc-500">動画ファイルでは使えません。</p>
              ) : !exposureSupport ? (
                <p className="text-zinc-500">
                  カメラを起動すると対応状況を表示します。
                </p>
              ) : !exposureSupport.manualExposure ? (
                <p className="text-amber-700 dark:text-amber-400">
                  この端末・ブラウザは露光時間の手動設定に対応していません。端末おまかせで動作します。
                </p>
              ) : (
                <>
                  <p className="text-zinc-600 dark:text-zinc-400">
                    対応範囲: シャッター {shutterRangeText(exposureSupport.exposureTime)}
                    {exposureSupport.iso
                      ? ` ／ ISO ${exposureSupport.iso.min}〜${exposureSupport.iso.max}`
                      : " ／ ISO 設定なし"}
                  </p>
                  <p className="font-mono text-xs text-zinc-500">
                    exposureTime {exposureSupport.exposureTime.min}〜
                    {exposureSupport.exposureTime.max}（刻み{" "}
                    {exposureSupport.exposureTime.step ?? "—"}）
                    {exposureSupport.iso
                      ? ` ／ ISO 刻み ${exposureSupport.iso.step ?? "—"}`
                      : ""}{" "}
                    ／ exposureMode {exposureSupport.exposureModes.join(", ")}
                  </p>
                  <select
                    className="rounded-lg border border-zinc-300 bg-transparent px-3 py-2 dark:border-zinc-700"
                    value={exposureMode}
                    onChange={(event) => setExposureMode(event.target.value)}
                    disabled={running || calibration.status === "running"}
                  >
                    <option value="calibrate">自動調整</option>
                    <option value="manual">手動</option>
                    <option value="device">端末おまかせ（自動露出）</option>
                  </select>
                  {exposureMode === "calibrate" ? (
                    <div className="flex flex-col gap-1">
                      <div className="flex flex-wrap gap-2">
                        {[
                          ["auto", "昼夜を自動判定"],
                          ["day", "昼"],
                          ["night", "夜"],
                        ].map(([value, label]) => (
                          <button
                            key={value}
                            type="button"
                            aria-pressed={calibrationScene === value}
                            disabled={running || calibration.status === "running"}
                            className={`rounded-full px-3 py-1.5 text-xs disabled:opacity-50 ${
                              calibrationScene === value
                                ? "bg-zinc-950 text-white dark:bg-white dark:text-black"
                                : "border border-zinc-300 dark:border-zinc-700"
                            }`}
                            onClick={() => setCalibrationScene(value)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                      <p className="text-xs text-zinc-500">
                        昼: ISO 最低で 1/100秒から短くしてちらつきと白飛びを抑える。夜: 1/100秒のまま ISO を上げ、YOLO が信号を検出できる明るさを探す（見つからなければ 1/60・1/30秒も試す）。
                      </p>
                    </div>
                  ) : null}
                  {exposureMode === "manual" ? (
                    <div className="flex flex-col gap-2">
                      <label className="flex items-center gap-2">
                        シャッター
                        <select
                          className="rounded-lg border border-zinc-300 bg-transparent px-2 py-1 dark:border-zinc-700"
                          value={manualShutter}
                          onChange={(event) =>
                            setManualShutter(Number(event.target.value))
                          }
                        >
                          {MANUAL_SHUTTERS.filter((shutter) =>
                            isShutterSupported(exposureSupport, shutter),
                          ).map((shutter) => (
                            <option key={shutter} value={shutter}>
                              {formatShutter(shutter)}
                            </option>
                          ))}
                        </select>
                      </label>
                      {exposureSupport.iso ? (
                        <label className="text-zinc-600 dark:text-zinc-400">
                          ISO {manualIso}
                          <input
                            type="range"
                            min={exposureSupport.iso.min}
                            max={exposureSupport.iso.max}
                            step={exposureSupport.iso.step || 1}
                            value={manualIso ?? exposureSupport.iso.min}
                            className="mt-1 block w-full"
                            onChange={(event) =>
                              setManualIso(Number(event.target.value))
                            }
                          />
                        </label>
                      ) : null}
                    </div>
                  ) : null}
                  <button
                    type="button"
                    className={`self-start rounded-full px-4 py-2 disabled:opacity-50 ${
                      manualPending
                        ? "bg-emerald-700 font-medium text-white"
                        : "border border-zinc-300 dark:border-zinc-700"
                    }`}
                    disabled={
                      calibration.status === "running" ||
                      manualCheck?.status === "applying" ||
                      (running && exposureMode === "calibrate")
                    }
                    onClick={() =>
                      applyExposureSettings(exposureMode).catch((caught) =>
                        setError(
                          caught instanceof Error
                            ? caught.message
                            : "露光を設定できません。",
                        ),
                      )
                    }
                  >
                    {calibration.status === "running"
                      ? "調整中…"
                      : manualCheck?.status === "applying"
                        ? "適用中…"
                        : exposureMode === "calibrate"
                          ? "今すぐ自動調整"
                          : "設定を適用"}
                  </button>
                  {exposureMode === "manual" ? (
                    <div aria-live="polite" className="text-xs">
                      {manualCheck?.status === "applying" ? (
                        <p className="text-zinc-500">カメラに設定しています…</p>
                      ) : manualPending ? (
                        <p className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-amber-800 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
                          {manualCheck
                            ? `まだ適用されていない変更があります（${formatExposurePair({ shutter: manualShutter, iso: exposureSupport.iso ? manualIso : null })}）。「設定を適用」を押してください。`
                            : "まだ適用していません。値を選んで「設定を適用」を押してください。"}
                        </p>
                      ) : manualCheck?.status === "applied" ? (
                        <p className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-2 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950 dark:text-emerald-200">
                          ✓ 適用されました（{manualCheck.at}）
                          <br />
                          カメラの実際の値: {formatExposurePair(manualCheck.actual)}
                        </p>
                      ) : manualCheck?.status === "mismatch" ? (
                        <p className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-amber-800 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
                          ⚠ 要求どおりになっていません（{manualCheck.at}）
                          <br />
                          要求: {formatExposurePair(manualCheck.requested)} ／ 実際:{" "}
                          {formatExposurePair(manualCheck.actual)}
                          {!MANUAL_TRACK_MODES.has(manualCheck.actual.mode)
                            ? `（カメラの露出モードが「${trackExposureModeLabel[manualCheck.actual.mode] ?? manualCheck.actual.mode ?? "不明"}」のままです）`
                            : ""}
                          <br />
                          <span className="font-mono">
                            送った値: exposureTime {manualCheck.sent.exposureTime} ／ ISO{" "}
                            {manualCheck.sent.iso ?? "—"} → カメラの値: exposureMode{" "}
                            {manualCheck.actual.mode ?? "—"} ／ exposureTime{" "}
                            {manualCheck.actual.exposureTime ?? "—"} ／ ISO{" "}
                            {manualCheck.actual.iso ?? "—"}
                          </span>
                          {manualCheck.errors.length > 0 ? (
                            <>
                              <br />
                              エラー: {manualCheck.errors.join(" ／ ")}
                            </>
                          ) : (
                            <>
                              <br />
                              エラーは返っていません。カメラが値を受け付けなかったか、対応できる値に丸めた可能性があります。
                            </>
                          )}
                        </p>
                      ) : manualCheck?.status === "error" ? (
                        <p className="rounded-lg border border-red-300 bg-red-50 px-3 py-2 text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
                          適用に失敗しました（{formatExposurePair(manualCheck.requested)}）。
                        </p>
                      ) : null}
                    </div>
                  ) : null}
                  <p className="text-zinc-600 dark:text-zinc-400">
                    現在:{" "}
                    {appliedExposure
                      ? `${exposureModeLabel[appliedExposure.mode]}${appliedExposure.scene ? `（${sceneLabel[appliedExposure.scene]}）` : ""} ／ ${formatShutter(appliedExposure.shutter)} ／ ISO ${appliedExposure.iso ?? "—"}`
                      : "未設定"}
                  </p>
                  {appliedExposure?.shutter &&
                  !isFlickerSafe(appliedExposure.shutter) ? (
                    <p className="text-xs text-amber-700 dark:text-amber-400">
                      1/120秒より短いため、LED のちらつきが映る可能性があります。
                    </p>
                  ) : null}
                  {calibration.message ? (
                    <p className="text-xs text-zinc-600 dark:text-zinc-400">
                      {calibration.message}
                    </p>
                  ) : null}
                  {calibration.steps.length > 0 ? (
                    <table className="text-xs">
                      <thead>
                        <tr className="text-left text-zinc-500">
                          <th className="pr-2">要求</th>
                          <th className="pr-2">実際</th>
                          <th className="pr-2">反映</th>
                          <th className="pr-2">検出</th>
                          <th className="pr-2">判定可/点灯</th>
                          <th className="pr-2">明暗比</th>
                          <th className="pr-2">白飛び</th>
                          <th>主な失敗</th>
                        </tr>
                      </thead>
                      <tbody>
                        {calibration.steps.map((step, index) => (
                          <tr key={index}>
                            <td className="pr-2 whitespace-nowrap">
                              {formatExposurePair(step.target)}
                            </td>
                            <td className="pr-2 whitespace-nowrap">
                              {formatExposurePair(step)}
                            </td>
                            <td
                              className={`pr-2 ${
                                step.matched
                                  ? "text-emerald-700 dark:text-emerald-400"
                                  : "text-amber-700 dark:text-amber-400"
                              }`}
                            >
                              {step.matched ? "✓" : "⚠"}
                            </td>
                            <td className="pr-2">{step.found}</td>
                            <td className="pr-2">
                              {step.judgeable}/{step.lit}
                            </td>
                            <td className="pr-2">{step.contrast ?? "—"}</td>
                            <td className="pr-2">
                              {step.clipped_ratio === null
                                ? "—"
                                : `${Math.round(step.clipped_ratio * 100)}%`}
                            </td>
                            <td
                              className={`whitespace-nowrap ${
                                step.failure
                                  ? stageStyle[DIAGNOSIS[step.failure.code].stage].text
                                  : stageStyle.ok.text
                              }`}
                            >
                              {step.failure
                                ? `${DIAGNOSIS[step.failure.code].label} ${step.failure.count}/${step.failure.total}`
                                : "なし"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : null}
                </>
              )}
            </fieldset>

            <div className="flex flex-wrap gap-2">
              {LLM_PROVIDERS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => startAsGuideUser(item.id)}
                  disabled={guideStartBusy || Boolean(available && !available[item.id])}
                  className="rounded-full bg-yellow-400 px-5 py-2.5 text-sm font-bold text-black disabled:opacity-50"
                >
                  {guideStartLabel(item)}
                </button>
              ))}
              <button
                type="button"
                onClick={startExperiment}
                disabled={
                  running ||
                  preparing ||
                  detectorStatus === "loading" ||
                  calibration.status === "running"
                }
                className="rounded-full bg-emerald-700 px-5 py-2.5 text-sm font-medium text-white disabled:opacity-50"
              >
                {running
                  ? analyzing
                    ? "解析中…"
                    : "判定中…"
                  : detectorStatus === "loading"
                    ? "モデル読み込み中…"
                    : calibration.status === "running"
                      ? "露光を調整中…"
                      : "実験を開始（手動設定を使用）"}
              </button>
              <button
                type="button"
                onClick={() => {
                  stopLoop();
                  videoRef.current?.pause();
                  window.speechSynthesis?.cancel();
                }}
                disabled={!running && !preparing}
                className="rounded-full border border-zinc-300 px-5 py-2.5 text-sm dark:border-zinc-700 disabled:opacity-50"
              >
                停止
              </button>
            </div>
            <p className="text-xs leading-5 text-zinc-500">
              評価撮影は「GPTで案内と同じ手順で開始」または「Geminiで案内と同じ手順で開始」を使ってください（自動ズーム・自動露光。押したモデルで解析します）。
              「実験を開始」は右側の手動設定と、その時点の AI モデルを使います。信号判定のモデルは {MODEL_URL}{" "}
              から読み込みます。
            </p>
          </div>
        </section>

        {error ? (
          <p className="rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
            {error}
          </p>
        ) : null}

        <section className="rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-medium">
              失敗の診断（直近{FRAME_SUMMARY_FRAMES}フレーム ≒{" "}
              {(FRAME_SUMMARY_FRAMES * FRAME_INTERVAL_MS) / 1000}秒）
            </h2>
            <div className="flex gap-2">
              <button
                type="button"
                className="rounded-full border border-zinc-300 px-4 py-2 text-sm dark:border-zinc-700 disabled:opacity-50"
                onClick={() =>
                  downloadJson(`frame-diagnosis-${Date.now()}.json`, frameLog)
                }
                disabled={frameLog.length === 0}
              >
                JSONを保存（{frameLog.length}件）
              </button>
              <button
                type="button"
                className="rounded-full border border-zinc-300 px-4 py-2 text-sm dark:border-zinc-700 disabled:opacity-50"
                onClick={() => setFrameLog([])}
                disabled={frameLog.length === 0}
              >
                消去
              </button>
            </div>
          </div>
          {frameLog.length === 0 ? (
            <p className="mt-2 text-sm text-zinc-500">
              実験を開始すると、0.1秒ごとの判定がどの段階で失敗したかを記録します。
            </p>
          ) : (
            <div className="mt-3 flex flex-col gap-4">
              <DiagnosisSummary entries={frameLog.slice(0, FRAME_SUMMARY_FRAMES)} />
              <YoloOutputSummary entries={frameLog.slice(0, FRAME_SUMMARY_FRAMES)} />
              <div className="max-h-96 overflow-auto text-xs">
                <table className="w-full min-w-[1200px] border-collapse text-left">
                  <thead className="sticky top-0 bg-white dark:bg-zinc-950">
                    <tr className="border-b border-zinc-200 dark:border-zinc-800">
                      <th className="py-1.5 pr-3">時刻</th>
                      <th className="py-1.5 pr-3">診断</th>
                      <th className="py-1.5 pr-3">切り出し</th>
                      <th className="py-1.5 pr-3">露光</th>
                      <th className="py-1.5 pr-3">画面の明るさ</th>
                      <th className="py-1.5 pr-3">YOLO</th>
                      <th className="py-1.5 pr-3">枠（幅×高さ）</th>
                      <th className="py-1.5 pr-3">最高確信度 青/消/赤</th>
                      <th className="py-1.5 pr-3">最高の枠</th>
                      <th className="py-1.5 pr-3">横断歩道</th>
                      <th className="py-1.5 pr-3">上／下の明るさ</th>
                      <th className="py-1.5 pr-3">明暗比</th>
                      <th className="py-1.5 pr-3">白飛び</th>
                      <th className="py-1.5 pr-3">判定</th>
                    </tr>
                  </thead>
                  <tbody>
                    {frameLog.slice(0, FRAME_TABLE_ROWS).map((entry) => {
                      const stage = DIAGNOSIS[entry.code].stage;
                      return (
                        <tr
                          key={entry.id}
                          className="border-b border-zinc-100 font-mono dark:border-zinc-900"
                        >
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {formatLogTime(entry.time)}
                          </td>
                          <td
                            className={`py-1 pr-3 whitespace-nowrap font-sans font-medium ${stageStyle[stage].text}`}
                          >
                            {DIAGNOSIS[entry.code].label}
                            {entry.clipped ? "（白飛び多）" : ""}
                            {entry.error ? `: ${entry.error}` : ""}
                          </td>
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {entry.crop
                              ? getYoloView(entry.crop.viewId).label
                              : "—"}
                          </td>
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {entry.source === "camera"
                              ? `${formatShutter(entry.shutter)} / ISO ${entry.iso ?? "—"}${entry.exposure_matched === false ? " ⚠未反映" : ""}`
                              : "動画"}
                          </td>
                          <td className="py-1 pr-3">{entry.brightness ?? "—"}</td>
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {entry.yolo_label
                              ? `${detectionLabel[entry.yolo_label] ?? entry.yolo_label} ${entry.yolo_score}`
                              : "なし"}
                          </td>
                          <td className="py-1 pr-3">
                            {entry.box ? `${entry.box.width}×${entry.box.height}` : "—"}
                          </td>
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {entry.signal_scores
                              ? SIGNAL_LABELS.map(
                                  (name) => entry.signal_scores[name] ?? "—",
                                ).join(" / ")
                              : "—"}
                          </td>
                          <td className="py-1 pr-3 whitespace-nowrap">
                            {entry.best_signal?.box
                              ? `${entry.best_signal.box.width}×${entry.best_signal.box.height}`
                              : "—"}
                          </td>
                          <td className="py-1 pr-3">{entry.crosswalk_score ?? "—"}</td>
                          <td className="py-1 pr-3">
                            {entry.top_level === null || entry.top_level === undefined
                              ? "—"
                              : `${entry.top_level} / ${entry.bottom_level}`}
                          </td>
                          <td className="py-1 pr-3">{entry.contrast ?? "—"}</td>
                          <td className="py-1 pr-3">
                            {entry.clipped_ratio === null || entry.clipped_ratio === undefined
                              ? "—"
                              : `${Math.round(entry.clipped_ratio * 100)}%`}
                          </td>
                          <td className="py-1 pr-3 whitespace-nowrap font-sans">
                            {entry.code === "error"
                              ? "—"
                              : `${formatFrameJudgement(entry)}（${judgeMethodLabel[entry.method] ?? "—"}）`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="text-xs leading-5 text-zinc-500">
                <p>判定の流れと失敗の見分け方:</p>
                <ul className="list-disc pl-5">
                  <li>
                    <span className={stageStyle.exposure.text}>露光</span>
                    ：信号が見つからず、露光の設定がカメラに反映されていない、または画面全体が極端に暗い（明るさ8未満）・明るい（235超）。
                  </li>
                  <li>
                    <span className={stageStyle.box.text}>信号の枠</span>
                    ：YOLO が信号を見つけられない（確信度0.25未満）、または枠の高さが12px未満で明るさを測れない。
                  </li>
                  <li>
                    <span className={stageStyle.color.text}>赤青の判定</span>
                    ：枠は見つかったが YOLO の確信度が0.6未満で、上下の明るさでも決められない。明るいほうが80未満なら「暗くて消灯扱い」、上下の差が1.5倍未満なら「上下の差が小さい」。
                  </li>
                  <li>
                    「暗くて消灯扱い」は点滅の消灯中でも出ます。点灯しているはずなのに続く場合は、露光が暗すぎる可能性があります。
                  </li>
                </ul>
              </div>
            </div>
          )}
        </section>

        <section className="rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
          <h2 className="text-lg font-medium">信号点灯タイムライン（直近2秒）</h2>
          {liveTimeline ? (
            <div className="mt-3 flex flex-col gap-2">
              <TimelineRow label="判定結果" values={liveTimeline.raw} />
              <div className="mt-1 grid gap-1 text-sm sm:grid-cols-2">
                <p>
                  最新フレーム: {formatJudgement(latestDetection?.judgement)}（
                  {judgeMethodLabel[latestDetection?.judgement.method ?? "none"]}）
                </p>
                <p>
                  YOLO:{" "}
                  {latestDetection?.detection.label
                    ? `${detectionLabel[latestDetection.detection.label]}（${latestDetection.detection.score}）`
                    : "検出なし"}
                </p>
                <p>
                  上下の明るさ:{" "}
                  {latestDetection?.measurement
                    ? `上 ${latestDetection.measurement.top_level} ／ 下 ${latestDetection.measurement.bottom_level}（明暗比 ${latestDetection.measurement.contrast}）`
                    : "—"}
                </p>
                <p>
                  位置での判定: {formatJudgement(latestDetection?.position)}
                  {latestDetection?.measurement
                    ? ` ／ 白飛び ${Math.round(latestDetection.measurement.clipped_ratio * 100)}%`
                    : ""}
                </p>
                <p>判定: {verdictLabel[liveTimeline.verdict]}</p>
                <p>色: {liveTimeline.dominant_color}</p>
                <p>検出率: {Math.round(liveTimeline.detected_ratio * 100)}%</p>
                <p>最長の消灯: {liveTimeline.longest_off_run_ms} ms</p>
              </div>
              <p className="text-xs text-zinc-500">
                黄=点灯、灰=消灯、点線=検出なし・判定できず。YOLO の確信度が0.6以上ならクラスで、未満なら信号機の上半分（赤）と下半分（青）の明るさで判定します。
              </p>
            </div>
          ) : (
            <p className="mt-2 text-sm text-zinc-500">まだ判定はありません。</p>
          )}
        </section>

        <section
          aria-live="polite"
          className="rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950"
        >
          <h2 className="text-lg font-medium">最新の判定</h2>
          {lastResult ? (
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              <p className="sm:col-span-2 text-xl font-semibold">
                {lastResult.result.voice_message}
              </p>
              <p>推奨: {actionLabel[lastResult.result.recommended_action]}</p>
              <p>信号: {lastResult.result.signal_state}</p>
              <p>
                歩行者信号:{" "}
                {pedestrianSignalLabel[lastResult.result.pedestrian_signal_display] ??
                  lastResult.result.pedestrian_signal_display}
              </p>
              <p>
                YOLO 判定:{" "}
                {resultTimeline ? verdictLabel[resultTimeline.verdict] : "なし"}
              </p>
              <p>残り時間メーター: {formatCountdown(lastResult.result)}</p>
              <p>
                横断歩道:{" "}
                {lastResult.result.crosswalk_visible ? "あり" : "なし"}（
                {lastResult.result.crosswalk_distance_estimate}）
              </p>
              <p>
                横断歩道の帯:{" "}
                {formatStripeCount(
                  lastResult.result.crosswalk_stripe_count_estimate,
                )}
                ／範囲 {lastResult.result.crosswalk_stripe_extent}
              </p>
              <p>
                危険: {lastResult.result.approaching_hazard}（
                {lastResult.result.hazard_distance_estimate}）
              </p>
              <p>
                モデル: {lastResult.provider ?? "—"} / {lastResult.model ?? "—"}
              </p>
              <p>
                参照（窓の終端）: t=
                {formatEvalSeconds(lastResult.reference_end_s)}s
              </p>
              <p>
                YOLO遅延:{" "}
                {lastResult.yolo_delay_ms == null
                  ? "—"
                  : `${lastResult.yolo_delay_ms} ms`}
              </p>
              <p>LLMレイテンシ: {lastResult.latencyMs} ms</p>
              <p>
                推定コスト: ${lastResult.cost_usd_estimate?.toFixed(6)} / 回
              </p>
            </div>
          ) : (
            <p className="mt-2 text-sm text-zinc-500">まだ判定はありません。</p>
          )}
        </section>

        <section className="rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-medium">実験ログ（{logs.length}件）</h2>
            <div className="flex gap-2">
              <button
                type="button"
                className="rounded-full border border-zinc-300 px-4 py-2 text-sm dark:border-zinc-700"
                onClick={() =>
                  downloadJson(
                    `crosswalk-experiment-${Date.now()}.json`,
                    logs,
                  )
                }
                disabled={logs.length === 0}
              >
                JSONを保存
              </button>
              <button
                type="button"
                className="rounded-full border border-zinc-300 px-4 py-2 text-sm dark:border-zinc-700"
                onClick={() => setLogs([])}
                disabled={logs.length === 0}
              >
                ログを消去
              </button>
            </div>
          </div>
          <div className="mt-3 max-h-80 overflow-auto text-xs">
            {logs.length === 0 ? (
              <p className="text-zinc-500">ログはまだありません。</p>
            ) : (
              <table className="w-full min-w-[1180px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-zinc-200 dark:border-zinc-800">
                    <th className="py-2 pr-3">時刻</th>
                    <th className="py-2 pr-3">入力</th>
                    <th className="py-2 pr-3">参照t</th>
                    <th className="py-2 pr-3">YOLO遅延</th>
                    <th className="py-2 pr-3">LLM ms</th>
                    <th className="py-2 pr-3">露光</th>
                    <th className="py-2 pr-3">YOLO判定</th>
                    <th className="py-2 pr-3">信号</th>
                    <th className="py-2 pr-3">歩行者信号</th>
                    <th className="py-2 pr-3">残りメーター</th>
                    <th className="py-2 pr-3">横断歩道の帯</th>
                    <th className="py-2 pr-3">案内</th>
                  </tr>
                </thead>
                <tbody>
                  {logs.map((log) => (
                    <tr
                      key={log.timestamp + String(log.latency_ms)}
                      className="border-b border-zinc-100 dark:border-zinc-900"
                    >
                      <td className="py-2 pr-3 whitespace-nowrap">
                        {log.timestamp.replace("T", " ").slice(11, 19)}
                      </td>
                      <td className="py-2 pr-3">{log.source}</td>
                      <td className="py-2 pr-3 whitespace-nowrap">
                        {formatEvalSeconds(log.reference_end_s)}s
                      </td>
                      <td className="py-2 pr-3 whitespace-nowrap">
                        {log.yolo_delay_ms == null
                          ? "—"
                          : `${log.yolo_delay_ms}ms`}
                      </td>
                      <td className="py-2 pr-3">{log.latency_ms}</td>
                      <td className="py-2 pr-3 whitespace-nowrap">
                        {log.camera_exposure
                          ? `${log.camera_exposure.scene ? `${sceneLabel[log.camera_exposure.scene]} ` : ""}${formatShutter(log.camera_exposure.shutter)} / ISO ${log.camera_exposure.iso ?? "—"}`
                          : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.signal_timeline?.verdict
                          ? verdictLabel[log.signal_timeline.verdict]
                          : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.result?.signal_state || log.error || "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.result
                          ? pedestrianSignalLabel[
                              log.result.pedestrian_signal_display
                            ] ?? log.result.pedestrian_signal_display
                          : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.result ? formatCountdown(log.result) : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.result
                          ? `${formatStripeCount(log.result.crosswalk_stripe_count_estimate)} / ${log.result.crosswalk_stripe_extent}`
                          : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        {log.result?.voice_message || log.error}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
