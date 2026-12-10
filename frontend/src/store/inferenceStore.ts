import { create } from 'zustand';
import type { IdEvent } from '../types';

// A single detection box from DuckAnalyzer
// id is a number (-1 sentinel for unbound/untracked, never null).
// species is 'duck' or 'other_toys'.
export interface Detection {
  id: number;
  species: 'duck' | 'other_toys';
  confidence: number;
  isAnomaly: boolean;
  provisional: boolean;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] pixel corners from backend
  thumbnail: string | null; // base64 data URI, or null if the crop failed
}

// Two different things share this one field, because the backend does:
//   1. session["stats"]["status"] = "processing"   (once, before the frame loop)
//   2. session["stats"].update({"status": result["status"], ...})  (every frame,
//      overwriting #1 with whatever DuckAnalyzer returned)
// So "processing" is essentially never what you actually see live -- after
// frame 1 it's always one of the FrameStatus values below. The session-
// lifecycle values only show up before processing starts or after it ends.
export type SessionLifecycleStatus =
  | 'idle' | 'queued' | 'processing' | 'paused' | 'completed' | 'error' | 'stopped';
export type FrameStatus = 'WARMING' | 'NORMAL' | 'ANOMALY' | 'HAND';

export interface InferenceStats {
  [x: string]: any;
  session_id: string;
  status: SessionLifecycleStatus | FrameStatus;
  frames_processed: number;
  total_frames: number;
  progress: number;
  fps: number;
  latency_ms?: number | string | Record<string, any>;
  latency_breakdown?: any;
  detected_duck_count: number;
  expected_duck_count: number;
  detected_other_toy_count: number;
  anchor_locked: boolean;
  hand_detected: boolean;
  missing_ids: number[];
  added_ids: number[];
  excess_ids?: number[];
  excess_count?: number;
  other_ids: number[];
  reasons: string[];
  id_events?: IdEvent[];

  // Present on every poll response but previously untyped:
  detections: Detection[];
  video_width: number;
  video_height: number;
  original_filename: string | null;

  // Only present once the analyzer has actually started (i.e. not on the
  // very first "queued" response) -- optional so callers must check.
  output_dir?: string;
  results_json_path?: string;
  thumbnail_dir?: string;
  // Only present if config.yaml has save_raw_frames: true.
  frames_dir?: string;
  anomaly_frames_dir?: string;
}

interface InferenceStoreState {
  stats: InferenceStats;
  isVideoLoading: boolean;
  setVideoLoading: (loading: boolean) => void;
  setStats: (newStats: Partial<InferenceStats>) => void;
  replaceStats: (stats: InferenceStats) => void;
  resetStats: () => void;
  isRecording: boolean;
  setIsRecording: (recording: boolean) => void;
}

const initialStats: InferenceStats = {
  session_id: '',
  status: 'idle',
  frames_processed: 0,
  total_frames: 0,
  progress: 0,
  fps: 0,
  latency_ms: 0,
  detected_duck_count: 0,
  expected_duck_count: 18, // matches App.tsx's own default -- keep these two in sync if you change one
  detected_other_toy_count: 0,
  anchor_locked: false,
  hand_detected: false,
  missing_ids: [],
  added_ids: [],
  excess_ids: [],
  excess_count: 0,
  other_ids: [],
  reasons: [],
  detections: [],
  thumbnails: [],
  id_events: [],
  video_width: 0,
  video_height: 0,
  original_filename: null,
};

const toJpegDataUri = (val: unknown): string | undefined => {
  if (typeof val !== 'string' || !val) return undefined;
  return val.startsWith('data:image') ? val : `data:image/jpeg;base64,${val}`;
};

const normalizeThumbEntries = (rawThumbs: any): any[] => {
  if (Array.isArray(rawThumbs)) {
    return rawThumbs
      .filter((t) => t && t.id !== undefined && t.id !== null)
      .map((t) => ({
        ...t,
        thumbnail: toJpegDataUri(t.thumbnail) ?? t.thumbnail,
      }));
  }
  if (rawThumbs && typeof rawThumbs === 'object') {
    return Object.entries(rawThumbs)
      .filter(([, b64]) => typeof b64 === 'string' && b64.length > 0)
      .map(([tid, b64]) => ({
        id: Number.isFinite(Number(tid)) ? Number(tid) : tid,
        thumbnail: toJpegDataUri(b64),
      }));
  }
  return [];
};

const normalizeIdEvent = (ev: any): any => {
  if (!ev || typeof ev !== 'object') return ev;
  if (!ev.thumbnails || typeof ev.thumbnails !== 'object') return ev;
  const normThumbs: Record<string, string> = {};
  Object.entries(ev.thumbnails).forEach(([tid, val]) => {
    const uri = toJpegDataUri(val);
    if (uri) normThumbs[String(tid)] = uri;
  });
  return { ...ev, thumbnails: normThumbs };
};

export const useInferenceStore = create<InferenceStoreState>((set) => ({
  stats: initialStats,
  isVideoLoading: false,
  isRecording: false,
  setIsRecording: (recording) => set({ isRecording: recording }),
  setVideoLoading: (loading) => set({ isVideoLoading: loading }),
  setStats: (newStats) => set((state) => {
    const prevThumbs = Array.isArray(state.stats.thumbnails) ? state.stats.thumbnails : [];
    const incomingThumbs = normalizeThumbEntries(newStats.thumbnails);
    let mergedThumbnails = prevThumbs;
    if (incomingThumbs.length > 0) {
      const byId = new Map<string, any>();
      prevThumbs.forEach((t: any) => {
        byId.set(String(t.id), t);
      });
      let changed = false;
      incomingThumbs.forEach((t: any) => {
        const key = String(t.id);
        const prev = byId.get(key);
        if (!prev || prev.thumbnail !== t.thumbnail || prev.event !== t.event || prev.frame !== t.frame) {
          byId.set(key, {
            ...prev,
            ...t,
            thumbnail: t.thumbnail || prev?.thumbnail,
          });
          changed = true;
        }
      });
      if (changed) {
        mergedThumbnails = Array.from(byId.values());
      }
    }

    let mergedIdEvents = state.stats.id_events || [];
    if (Array.isArray(newStats.id_events) && newStats.id_events.length > 0) {
      const seen = new Set(
        mergedIdEvents.map((ev: any) => `${ev?.frame_index}_${ev?.type}_${(ev?.ids || []).join(',')}`)
      );
      const additions: any[] = [];
      newStats.id_events.forEach((ev: any) => {
        if (!ev || !ev.type) return;
        const sig = `${ev.frame_index}_${ev.type}_${(ev.ids || []).join(',')}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          additions.push(normalizeIdEvent(ev));
        }
      });
      if (additions.length > 0) {
        mergedIdEvents = [...mergedIdEvents, ...additions].slice(-100);
      }
    }

    const rawStatus = (newStats.status ?? state.stats.status) as string;
    const isWarming = rawStatus === 'WARMING' || newStats.state === 'start';
    const isPausedHand = Boolean(newStats.hand_detected ?? newStats.paused ?? (rawStatus === 'HAND'));
    const anchorLocked =
      typeof newStats.anchor_locked === 'boolean'
        ? newStats.anchor_locked
        : (!isWarming && (rawStatus === 'NORMAL' || rawStatus === 'ANOMALY' || rawStatus === 'HAND'));
    const detectedDuckCount =
      newStats.detected_duck_count ??
      newStats.counts?.ducks ??
      (isPausedHand ? state.stats.detected_duck_count : 0);
    const detectedOtherToyCount =
      newStats.detected_other_toy_count ??
      newStats.counts?.non_ducks ??
      (isPausedHand ? state.stats.detected_other_toy_count : 0);
    const latencyBreakdown =
      newStats.latency_breakdown ??
      (typeof newStats.latency_ms === 'object' && newStats.latency_ms !== null
        ? newStats.latency_ms
        : state.stats.latency_breakdown);

    return {
      stats: {
        ...state.stats,
        ...newStats,
        detected_duck_count: detectedDuckCount,
        detected_other_toy_count: detectedOtherToyCount,
        anchor_locked: anchorLocked,
        hand_detected: isPausedHand,
        latency_breakdown: latencyBreakdown,
        thumbnails: mergedThumbnails,
        id_events: mergedIdEvents,
      },
    };
  }),
  replaceStats: (stats) => set({
    stats: {
      ...stats,
      thumbnails: normalizeThumbEntries(stats.thumbnails),
      id_events: Array.isArray(stats.id_events) ? stats.id_events.map(normalizeIdEvent) : [],
    },
  }),
  resetStats: () => set({ stats: initialStats }),
}));
