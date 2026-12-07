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
  | 'idle' | 'queued' | 'processing' | 'completed' | 'error' | 'stopped';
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

export const useInferenceStore = create<InferenceStoreState>((set) => ({
  stats: initialStats,
  isVideoLoading: false,
  isRecording: false,
  setIsRecording: (recording) => set({ isRecording: recording }),
  setVideoLoading: (loading) => set({ isVideoLoading: loading }),
  setStats: (newStats) => set((state) => {
    let mergedThumbnails = state.stats.thumbnails || [];
    if (Array.isArray(newStats.thumbnails) && newStats.thumbnails.length > 0) {
      const byId = new Map<string, any>();
      mergedThumbnails.forEach((t: any) => {
        byId.set(String(t.id), t);
      });
      let changed = false;
      newStats.thumbnails.forEach((t: any) => {
        const key = String(t.id);
        const prev = byId.get(key);
        if (!prev || prev.thumbnail !== t.thumbnail || prev.event !== t.event || prev.frame !== t.frame) {
          byId.set(key, {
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
          additions.push(ev);
        }
      });
      if (additions.length > 0) {
        mergedIdEvents = [...mergedIdEvents, ...additions].slice(-100);
      }
    }
    return {
      stats: {
        ...state.stats,
        ...newStats,
        thumbnails: mergedThumbnails,
        id_events: mergedIdEvents,
      },
    };
  }),
  replaceStats: (stats) => set({ stats }),
  resetStats: () => set({ stats: initialStats }),
}));
