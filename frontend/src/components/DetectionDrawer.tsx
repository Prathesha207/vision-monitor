

import React from 'react';
import { AnomalyStatus, DuckEntity, DetectionMetrics, LogEntry, CameraConfig, IdEvent } from '../types';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  ShieldCheck,
  Activity,
  Layers,
  ArrowUp,
  ArrowDown,
  Hand,
  History,
} from 'lucide-react';
import { Badge, IconButton } from './ui';
import { playWaterDropSound } from '../utils/audio';
import { DetectionGallery } from './AnomalyGallery';
import { useInferenceStore } from '../store/inferenceStore';
import { CameraImageAdjustmentsCard } from './CameraImageAdjustmentsCard';

interface DetectionDrawerProps {
  isOpen: boolean;
  onToggle: () => void;
  anomalyStatus: AnomalyStatus;
  ducks: DuckEntity[];
  metrics: DetectionMetrics;
  selectedDuckId: string | null;
  onSelectDuck: (id: string | null) => void;
  isStandby?: boolean;
  logs?: LogEntry[];
  isCameraSource?: boolean;
  isCameraConnected?: boolean;
  cameraConfig?: CameraConfig;
  onUpdateCameraConfig?: (newConfig: Partial<CameraConfig>) => void;
  isRecording?: boolean;
  onShowToast?: (type: 'error' | 'success' | 'info', message: string) => void;
  onClearVideo?: () => void;
}

export const DetectionDrawer: React.FC<DetectionDrawerProps> = ({
  isOpen,
  onToggle,
  anomalyStatus,
  ducks,
  metrics,
  selectedDuckId,
  onSelectDuck,
  isStandby = false,
  logs = [],
  isCameraSource = false,
  isCameraConnected = false,
  cameraConfig,
  onUpdateCameraConfig,
  isRecording = false,
  onShowToast,
  onClearVideo,
}) => {
  const mlStats = useInferenceStore((state) => state.stats);
  const [showIdEvents, setShowIdEvents] = React.useState(false);
  const idEvents: IdEvent[] = Array.isArray(mlStats.id_events) ? mlStats.id_events : [];

  React.useEffect(() => {
    if (idEvents.length === 0) {
      setShowIdEvents(false);
    }
  }, [idEvents.length]);

  const formatIdList = (ids: number[], type: string) => {
    if (!ids || ids.length === 0) return type === 'sudden_jump' ? 'Scene re-checked' : '--';
    const labels = ids.map((n) => `#${String(n).padStart(2, '0')}`);
    return type === 'swapped' ? labels.join(' ↔ ') : labels.join(', ');
  };

  const getIdEventMeta = (type: string) => {
    switch (type) {
      case 'swapped':
        return {
          label: 'SWAPPED',
          badgeClass: 'bg-[var(--accent-pond-subtle)] text-[var(--accent-pond)] border-[var(--accent-pond)]/30',
        };
      case 'rematched':
        return {
          label: 'REMATCHED',
          badgeClass: 'bg-violet-500/15 text-violet-600 dark:text-violet-400 border-violet-500/30',
        };
      case 'back':
        return {
          label: 'RETURNED',
          badgeClass: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30',
        };
      case 'new':
        return {
          label: 'NEW ID',
          badgeClass: 'bg-cyan-500/15 text-cyan-600 dark:text-cyan-400 border-cyan-500/30',
        };
      case 'missing':
        return {
          label: 'MISSING',
          badgeClass: 'bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30',
        };
      case 'sudden_jump':
        return {
          label: 'JUMP',
          badgeClass: 'bg-rose-500/15 text-rose-600 dark:text-rose-400 border-rose-500/30',
        };
      default:
        return {
          label: type.toUpperCase(),
          badgeClass: 'bg-[var(--bg-card-subtle)] text-[var(--text-secondary)] border-[var(--border-color)]',
        };
    }
  };

  // Format uptime in hh:mm:ss
  const formatTime = (seconds: number) => {
    if (!isFinite(seconds) || isNaN(seconds)) return '00:00:00';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    const hrs = Math.floor(mins / 60);
    return `${hrs.toString().padStart(2, '0')}:${(mins % 60).toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  // If we have actual ML stats, use those! Otherwise fallback to mock metrics.
  const displayFps = mlStats.status !== 'idle' ? mlStats.fps : metrics.fps;
  const displayFrames = mlStats.status !== 'idle' ? mlStats.frames_processed : metrics.framesProcessed;
  const displayProgress = mlStats.status !== 'idle' ? mlStats.progress : 100;
  const rawLatency = mlStats.latency_ms;
  const displayLatency = typeof rawLatency === 'number'
    ? rawLatency
    : typeof rawLatency === 'object' && (rawLatency as any)?.total != null
      ? (rawLatency as any).total
      : rawLatency;
  const hasLatency = displayLatency !== null && displayLatency !== undefined && displayLatency !== '' && displayLatency !== 0 && displayLatency !== '0';

  // Calculate uptime strictly from frames / fps, defaulting to 30fps if unknown
  const fpsForTime = displayFps > 0 ? displayFps : 30;
  const computedUptime = displayFrames / fpsForTime;

  const speciesList = Array.from(new Set(ducks.map((d) => d.species))).join(', ') || '--';
  const isEmptyState = ducks.length === 0;
  const anomalyDucks = ducks.filter((d) => d.isAnomaly && !d.provisional);
  const hasDetections = ducks.length > 0;
  const isHand = anomalyStatus.message === 'HAND DETECTED';
  const isWarming = anomalyStatus.message === 'WARMING';

  if (!isOpen) {
    return (
      <button
        onClick={() => {
          playWaterDropSound();
          onToggle();
        }}
        title="Open Detection Details"
        className="fixed right-3 top-1/2 transform -translate-y-1/2 z-40 flex items-center gap-1.5 px-2.5 py-4 rounded-l-2xl bg-[var(--bg-card)] border border-r-0 border-[var(--border-color)] shadow-md text-xs font-semibold text-[var(--text-primary)] group hover:bg-[var(--btn-secondary-hover)] cursor-pointer"
      >
        <ChevronLeft className="w-4 h-4 text-[var(--accent-pond)] group-hover:-translate-x-0.5 transition-transform" />
        <span className="[writing-mode:vertical-lr] tracking-wider uppercase text-[10px] text-[var(--text-secondary)]">
          {isEmptyState ? 'Standby' : isHand ? 'Hand Present' : isWarming ? 'Warming Up' : anomalyStatus.isAnomaly ? 'Anomaly Alert' : 'Detection Details'}
        </span>
      </button>
    );
  }

  // Theme-responsive classes for Card 1 (Overview)
  const cardBgClass = 'bg-[var(--bg-card)] border-[var(--border-color)]';

  const headerColorClass = isEmptyState
    ? 'text-[var(--text-secondary)]'
    : isHand
      ? 'text-amber-500 dark:text-amber-400 font-bold'
      : isWarming
        ? 'text-amber-500 dark:text-amber-400 font-bold'
        : anomalyStatus.isAnomaly
          ? 'text-[var(--status-anomaly-text)]'
          : 'text-emerald-600 dark:text-emerald-400 font-bold';

  const headerIconClass = isEmptyState
    ? 'text-[var(--accent-pond)]'
    : isHand
      ? 'text-amber-500 dark:text-amber-400'
      : isWarming
        ? 'text-amber-500 dark:text-amber-400'
        : anomalyStatus.isAnomaly
          ? 'text-[var(--status-anomaly-text)]'
          : 'text-emerald-600 dark:text-emerald-400';

  return (
    <aside className="w-full lg:w-[21rem] xl:w-[23rem] 2xl:w-[25rem] h-auto lg:h-full flex-shrink-0 flex flex-col md:flex-row lg:flex-col gap-3 min-h-0 overflow-y-auto invisible-scrollbar items-stretch">

      {/* 1. INFERENCE & METRICS OVERVIEW CARD */}
      <div
        className={`p-3.5 rounded-2xl border shadow-xs flex flex-col w-full md:w-1/2 lg:w-full min-h-[220px] lg:min-h-[230px] shrink-0 justify-between overflow-hidden ${cardBgClass}`}
      >

        {/* Card Header */}
        <div className="flex items-center justify-between pb-2 border-b border-[var(--border-color)] shrink-0">
          <div className="flex items-center gap-2">
            {isEmptyState ? (
              <Activity className={`w-4 h-4 ${headerIconClass}`} />
            ) : isHand ? (
              <Hand className={`w-4 h-4 ${headerIconClass}`} />
            ) : anomalyStatus.isAnomaly ? (
              <AlertTriangle className={`w-4 h-4 ${headerIconClass}`} />
            ) : (
              <ShieldCheck className={`w-4 h-4 ${headerIconClass}`} />
            )}
            <span className={`font-semibold text-xs tracking-wider uppercase ${headerColorClass}`}>
              {isEmptyState ? 'Inference Details' : isHand ? 'Hand Present' : isWarming ? 'Warming Up' : anomalyStatus.isAnomaly ? 'Anomaly Detection' : 'Normal'}
            </span>
          </div>
          <div className="flex items-center gap-2">
            {!isEmptyState && (
              <Badge variant={isHand ? 'warning' : isWarming ? 'warning' : anomalyStatus.isAnomaly ? 'anomaly' : 'normal'}>
                {isHand ? 'Hand Present' : isWarming ? 'Warming' : anomalyStatus.isAnomaly ? 'Anomaly' : 'Normal'}
              </Badge>
            )}
            <IconButton
              size="sm"
              variant="ghost"
              aria-label="Close Drawer"
              title="Close Drawer"
              icon={<ChevronRight className="w-4 h-4 text-[var(--accent-pond)]" />}
              onClick={() => {
                playWaterDropSound();
                onToggle();
              }}
            />
          </div>
        </div>

        {/* Card 1 Body */}
        <div className="pt-2 flex-1 flex flex-col justify-between overflow-hidden">
          {isEmptyState ? (
            <div className="flex-1 flex flex-col items-center justify-center py-4 px-2 text-center text-[var(--text-secondary)]">
              <div className="w-12 h-12 rounded-2xl bg-[var(--accent-pond-subtle)] border border-[var(--border-color)] flex items-center justify-center mb-3 shadow-xs">
                <Activity className="w-6 h-6 text-[var(--accent-pond)] animate-pulse" />
              </div>
              <p className="text-sm font-bold text-[var(--text-primary)]">
                {anomalyStatus.message === 'NO CAMERA'
                  ? 'Camera Offline'
                  : isStandby
                    ? 'Stream Inactive'
                    : 'Stream Active'}
              </p>
              <p className="text-xs mt-1 max-w-[230px] leading-relaxed text-[var(--text-secondary)]">
                {anomalyStatus.subMessage || (isStandby
                  ? 'Connect an OAK camera or switch to video mode to begin live YOLOv8 anomaly evaluation.'
                  : 'Waiting for YOLOv8 to detect objects...')}
              </p>

              <div className="mt-3 px-3.5 py-1.5 rounded-xl bg-[var(--accent-pond-subtle)] border border-[var(--border-color)] text-xs font-mono text-[var(--accent-pond)] flex items-center gap-2 shadow-2xs">
                <span className="w-2 h-2 rounded-full bg-[var(--accent-pond)]" />
                <span>Expected: <strong className="text-[var(--text-primary)] font-bold">{anomalyStatus.expectedCount}</strong> &middot; Detected: <strong className="text-[var(--text-primary)] font-bold">0</strong></span>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex flex-col justify-between overflow-hidden">
              {/* Large Numbers Area */}
              <div className="py-1 shrink-0">
                <div className="flex items-baseline gap-2">
                  <span className="text-3xl sm:text-4xl font-bold text-[var(--text-primary)] leading-none">
                    {anomalyStatus.detectedCount}
                  </span>
                  <span className="text-xs sm:text-sm font-medium text-[var(--text-secondary)]">
                    detected &middot; expected
                  </span>
                  <span className="text-lg sm:text-xl font-bold text-[var(--text-secondary)]">
                    {anomalyStatus.expectedCount}
                  </span>
                </div>

                {isHand ? (
                  <div className="mt-1 flex items-center gap-1.5 text-xs font-semibold text-amber-600 dark:text-amber-400">
                    <Hand className="w-3.5 h-3.5 shrink-0 text-amber-500" />
                    <span>Evaluation paused &middot; Hand in target area</span>
                  </div>
                ) : anomalyStatus.difference !== 0 ? (
                  <div className={`mt-1 flex items-center gap-1.5 text-xs font-semibold ${anomalyStatus.isAnomaly ? 'text-[var(--status-anomaly-text)]' : 'text-[var(--status-normal-text)]'
                    }`}>
                    {anomalyStatus.difference > 0 ? (
                      <ArrowUp className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <ArrowDown className="w-3.5 h-3.5 shrink-0" />
                    )}
                    <span>
                      {Math.abs(anomalyStatus.difference)} {anomalyStatus.difference > 0 ? 'above' : 'below'} expected count
                    </span>
                  </div>
                ) : isWarming ? (
                  <div className="mt-1 text-xs font-semibold text-amber-500 dark:text-amber-400 flex items-center gap-1.5 animate-pulse">
                    <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                    <span>Warming up — acquiring target lock...</span>
                  </div>
                ) : (
                  <div className="mt-1 text-xs font-semibold text-emerald-600 dark:text-emerald-400 flex items-center gap-1.5">
                    <ShieldCheck className="w-3.5 h-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
                    <span>Perfect match with expected count</span>
                  </div>
                )}
              </div>

              {/* Warning Banner */}
              {anomalyStatus.foreignSpecies.length > 0 && (
                <div className="my-1.5 p-1.5 rounded-xl flex items-start gap-2 bg-[var(--status-warn-bg)] border border-[var(--status-warn-border)] text-[var(--status-warn-text)] text-[11px] font-medium shrink-0">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span className="leading-tight">
                    {anomalyStatus.foreignCount ? `${anomalyStatus.foreignCount} ` : ''}Non-duck ({anomalyStatus.foreignSpecies.join(', ')}) detected
                  </span>
                </div>
              )}

              {anomalyStatus.type === 'FALSE_MASK' && (
                <div className="my-1.5 p-1.5 rounded-xl flex items-start gap-2 bg-rose-500/15 border border-rose-500/40 text-rose-600 dark:text-rose-400 text-[11px] font-medium shrink-0">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span className="leading-tight">
                    {anomalyStatus.subMessage || 'Excess mask detected on duck'}
                  </span>
                </div>
              )}

              {anomalyStatus.type === 'OVER_COUNT' && (
                <div className="my-1.5 p-1.5 rounded-xl flex items-start gap-2 bg-amber-500/15 border border-amber-500/40 text-amber-600 dark:text-amber-300 text-[11px] font-medium shrink-0">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span className="leading-tight">
                    {anomalyStatus.subMessage || 'Excess ducks detected above expected count'}
                  </span>
                </div>
              )}

              {/* Stream Metrics Block */}
              <div className="mt-1.5 shrink-0">
                <div className="flex justify-between items-center mb-1 px-0.5">
                  <div className="text-[11px]">
                    <span className="text-[var(--text-secondary)]">Species </span>
                    <span className="font-bold text-[var(--text-primary)]">{speciesList}</span>
                  </div>
                  <div className="text-[11px]">
                    <span className="text-[var(--text-secondary)]">Confidence </span>
                    <span className="font-bold text-[var(--accent-pond)]">{`${(metrics.avgConfidence * 100).toFixed(1)}%`}</span>
                  </div>
                </div>

                <div className="p-2 rounded-xl border border-[var(--border-color)] bg-[var(--bg-card-subtle)] flex flex-col gap-1.5">
                  <div className="flex justify-between items-center">

                    <Badge variant="active" size="sm" dot className="mr-1 hidden xl:inline-flex">
                      {isCameraSource ? 'LIVE CAMERA' : 'VIDEO INFERENCE'}
                    </Badge>
                    <div className="flex items-center gap-2">
                      <Badge
                        variant={mlStats.anchor_locked ? 'active' : 'warning'}
                        size="sm"
                      >
                        {mlStats.anchor_locked ? 'Lock: YES' : 'Lock: WARMING'}
                      </Badge>

                      <div className="font-mono text-xs">
                        <span className="font-bold text-[var(--text-primary)]">{displayFps.toFixed(1)}</span>
                        <span className="text-[var(--text-secondary)] ml-1">fps</span>
                      </div>

                      {hasLatency && (
                        <>
                          <span className="text-[var(--border-color)] text-[10px]">&bull;</span>
                          <div
                            className="font-mono text-xs"
                            title={
                              mlStats.latency_breakdown && typeof mlStats.latency_breakdown === 'object'
                                ? `Inference latency: ${displayLatency}ms (Models: ${mlStats.latency_breakdown.models ?? 'N/A'}ms, Total: ${mlStats.latency_breakdown.total ?? displayLatency}ms)`
                                : `Inference latency: ${displayLatency}ms`
                            }
                          >
                            <span className="font-bold text-[var(--text-primary)]">{displayLatency}</span>
                            <span className="text-[var(--text-secondary)] ml-0.5 text-[10px]">ms</span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Progress: Real Progress Bar for Video, Live Status for Infinite Camera */}
                  {isCameraSource ? (
                    <div className="flex justify-between items-center text-[10px] text-[var(--text-secondary)] pt-0.5">
                      <span className="flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400 font-bold">
                        <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                        Live Continuous Feed
                      </span>
                      <span className="font-mono">{displayFrames.toLocaleString()} frames</span>
                    </div>
                  ) : (
                    <div className="space-y-1">
                      <div className="flex justify-between items-center text-[10px] text-[var(--text-secondary)]">
                        <span>Processing Progress</span>
                        <span className="font-mono font-bold text-[var(--accent-pond)]">{Math.round(displayProgress)}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-[var(--btn-secondary-border)] rounded-full overflow-hidden relative">
                        <div
                          className="h-full rounded-full bg-[var(--accent-pond)] transition-all duration-300 ease-out"
                          style={{ width: `${Math.max(0, Math.min(100, displayProgress))}%` }}
                        />
                      </div>
                      <div className="flex justify-between items-center font-mono text-[10px] text-[var(--text-secondary)]">
                        <span>{displayFrames.toLocaleString()} frames</span>
                        <span>{formatTime(computedUptime)}</span>
                      </div>
                      {/* {displayProgress >= 100 && onClearVideo && (
                        <div className="pt-1.5 flex items-center justify-between border-t border-[var(--border-color)] mt-1">
                          <span className="text-[10px] font-bold text-emerald-500 flex items-center gap-1">
                            <ShieldCheck className="w-3 h-3" />
                            Completed
                          </span>
                          <button
                            onClick={() => {
                              playWaterDropSound();
                              onClearVideo();
                            }}
                            title="Clear video and all detection cards"
                            className="flex items-center gap-1 px-2 py-0.5 rounded-lg text-[10px] font-bold bg-rose-500/10 hover:bg-rose-500 text-rose-500 hover:text-white border border-rose-500/30 transition-all cursor-pointer"
                          >
                            <Trash2 className="w-2.5 h-2.5" />
                            <span>Clear Video &amp; Cards</span>
                          </button>
                        </div>
                      )} */}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 2. DETECTION GALLERY CARD (Row aligned on tablet, fixed height, strictly no inner scroll) */}
      <div
        className="p-3.5 rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] shadow-xs flex flex-col w-full md:w-1/2 lg:w-full md:h-[370px] lg:h-auto min-h-[320px] flex-1 overflow-hidden justify-between"
      >
        <div className="flex items-center justify-between mb-2 pb-2 border-b border-[var(--border-color)] shrink-0 px-0.5">
          <div className="flex items-center gap-1.5">
            <Layers className="w-4 h-4 text-[var(--accent-pond)]" />
            <span className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
              Detection Gallery
            </span>
          </div>
          {hasDetections && (
            <div className="flex items-center gap-1.5">
              {idEvents.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    playWaterDropSound();
                    setShowIdEvents((prev) => !prev);
                  }}
                  title={showIdEvents ? 'Return to Detection Gallery' : 'View ID swap, rematch & tracking events'}
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-[9.5px] font-bold border transition-colors cursor-pointer ${
                    showIdEvents
                      ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)]'
                      : 'bg-[var(--accent-pond-subtle)] text-[var(--accent-pond)] border-[var(--accent-pond)]/30 hover:opacity-90'
                  }`}
                >
                  <History className="w-2.5 h-2.5" />
                  <span>{showIdEvents ? 'Gallery' : `Events ${idEvents.length}`}</span>
                </button>
              )}
              {anomalyDucks.length > 0 && (
                <span className="px-1.5 py-0.5 rounded-full text-[9px] font-bold bg-[var(--status-anomaly-bg)] text-[var(--status-anomaly-text)] border border-[var(--status-anomaly-border)]">
                  {anomalyDucks.length} Alert{anomalyDucks.length !== 1 ? 's' : ''}
                </span>
              )}
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${anomalyStatus.isAnomaly && (anomalyStatus.difference !== 0 || anomalyStatus.type === 'OVER_COUNT' || anomalyStatus.type === 'UNDER_COUNT')
                ? 'bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/30'
                : 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30'
                }`}>
                {ducks.length} Total
              </span>
            </div>
          )}
        </div>

        <div className="w-full flex-1 min-h-0 flex flex-col overflow-hidden">
          {showIdEvents && idEvents.length > 0 ? (
            <div className="flex flex-col gap-1.5 w-full flex-1 min-h-0 overflow-y-auto custom-scrollbar pr-0.5">
              {[...idEvents].reverse().map((ev, idx) => {
                const meta = getIdEventMeta(ev.type);
                const thumbEntries = ev.thumbnails ? Object.entries(ev.thumbnails) : [];
                return (
                  <div
                    key={`${ev.frame_index}-${ev.type}-${idx}`}
                    className="p-2 rounded-xl border border-[var(--border-color)] bg-[var(--bg-card-subtle)] flex flex-col gap-1.5 shrink-0"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className={`px-1.5 py-0.2 rounded text-[8.5px] font-bold border shrink-0 ${meta.badgeClass}`}>
                          {meta.label}
                        </span>
                        <span className="text-[11px] font-mono font-bold text-[var(--text-primary)] truncate">
                          {formatIdList(ev.ids, ev.type)}
                        </span>
                      </div>
                      <span className="text-[9.5px] font-mono text-[var(--text-secondary)] shrink-0">
                        f.{ev.frame_index}
                      </span>
                    </div>
                    {thumbEntries.length > 0 && (
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {thumbEntries.map(([tid, src]) => (
                          <button
                            key={tid}
                            type="button"
                            onClick={() => {
                              playWaterDropSound();
                              onSelectDuck(String(tid));
                            }}
                            title={`Select Duck #${String(tid).padStart(2, '0')}`}
                            className="flex items-center gap-1 pr-1.5 rounded-md border border-[var(--border-color)] bg-[var(--bg-card)] hover:border-[var(--accent-pond)] overflow-hidden cursor-pointer transition-colors"
                          >
                            <img
                              src={src}
                              alt={`Duck ${tid}`}
                              className="w-6 h-6 object-cover bg-stone-800"
                            />
                            <span className="text-[9px] font-mono font-bold text-[var(--text-primary)]">
                              #{String(tid).padStart(2, '0')}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ) : hasDetections ? (
            <>
              {idEvents.length > 0 && (() => {
                const latest = idEvents[idEvents.length - 1];
                const meta = getIdEventMeta(latest.type);
                return (
                  <button
                    type="button"
                    onClick={() => {
                      playWaterDropSound();
                      setShowIdEvents(true);
                    }}
                    className="mb-1.5 px-2 py-1 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card-subtle)] hover:border-[var(--accent-pond)] flex items-center justify-between gap-2 text-left shrink-0 cursor-pointer transition-colors"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className={`px-1 py-0.2 rounded text-[8px] font-bold border shrink-0 ${meta.badgeClass}`}>
                        {meta.label}
                      </span>
                      <span className="text-[10px] font-mono font-semibold text-[var(--text-primary)] truncate">
                        {formatIdList(latest.ids, latest.type)}
                      </span>
                    </div>
                    <span className="text-[9px] font-mono text-[var(--accent-pond)] font-bold shrink-0">
                      f.{latest.frame_index} &rsaquo;
                    </span>
                  </button>
                );
              })()}
              <DetectionGallery
                ducks={ducks}
                selectedDuckId={selectedDuckId}
                onSelectDuck={onSelectDuck}
                anomalyStatus={anomalyStatus}
                expectedCount={anomalyStatus.expectedCount}
              />
            </>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center py-4 px-4 text-center text-[var(--text-secondary)] bg-[var(--bg-card-subtle)] rounded-xl border border-[var(--border-color)]">
              <div className="w-12 h-12 rounded-2xl bg-[var(--status-normal-bg)] border border-[var(--status-normal-border)] flex items-center justify-center mb-3 shadow-xs">
                <ShieldCheck className="w-6 h-6 text-[var(--status-normal-text)]" />
              </div>
              <p className="text-sm font-bold text-[var(--text-primary)]">
                {isEmptyState ? 'Awaiting Feed Stream' : 'No Objects Detected'}
              </p>
              <p className="text-xs mt-1 text-[var(--text-secondary)] max-w-[220px] leading-relaxed">
                {isEmptyState
                  ? 'Detected objects will appear here ordered by ID.'
                  : 'Start the live stream to evaluate detections.'}
              </p>
            </div>
          )}
        </div>
      </div>

      {/* 2. CAMERA IMAGE ADJUSTMENTS CARD (Shown in Sidebar when Camera is connected) */}
      {isCameraSource && isCameraConnected && (
        <CameraImageAdjustmentsCard
          cameraId={cameraConfig?.id}
          config={cameraConfig}
          onUpdateConfig={onUpdateCameraConfig}
          isLive={true}
          isRecording={isRecording}
          onShowToast={onShowToast}
        />
      )}
    </aside>
  );
};
