import React, { useState, useEffect, useRef, useCallback } from 'react';
import { SlidersHorizontal, RotateCcw, Focus, Sun, Zap, CheckCircle2, Save, Lock, Check, Loader2, FolderOpen, X } from 'lucide-react';
import { CameraConfig } from '../types';
import { cameraService } from './service/cameraService';
import { useInferenceStore } from '../store/inferenceStore';
import { FolderBrowserModal, pickSystemFolder } from './FolderBrowserModal';

interface CameraImageAdjustmentsCardProps {
  cameraId?: number | string | null;
  config?: CameraConfig;
  onUpdateConfig?: (newConfig: Partial<CameraConfig>) => void;
  isLive?: boolean;
  isRecording?: boolean;
  onShowToast?: (type: 'error' | 'success' | 'info', message: string) => void;
}

function normalizeExposureMs(val: unknown, fallback: number = 16): number {
  if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) return fallback;
  const ms = val > 1000 ? Math.round(val / 1000) : Math.round(val);
  return Math.max(1, Math.min(33, ms));
}

export const CameraImageAdjustmentsCard: React.FC<CameraImageAdjustmentsCardProps> = ({
  cameraId,
  config,
  onUpdateConfig,
  isRecording = false,
  onShowToast,
}) => {
  const storeIsRecording = useInferenceStore((state) => state.isRecording);
  const controlsLocked = Boolean(isRecording || storeIsRecording);

  // Mode: 'auto' (default streaming, no hunting, sliders hidden) vs 'manual' (sliders visible)
  const [mode, setMode] = useState<'auto' | 'manual'>(config?.controlMode === 'manual' ? 'manual' : 'auto');

  const [exposure, setExposure] = useState<number>(() => normalizeExposureMs(config?.exposure, 16));
  const [gain, setGain] = useState<number>(config?.gain ?? 400);
  const [focus, setFocus] = useState<number>((typeof config?.focus === 'number' && config.focus > 0) ? config.focus : 120);
  const [brightness, setBrightness] = useState<number>(config?.brightness ?? 0);
  const [contrast, setContrast] = useState<number>(config?.contrast ?? 50);
  const [syncStatus, setSyncStatus] = useState<'synced' | 'adjusting'>('synced');
  const [isSavingToDb, setIsSavingToDb] = useState<boolean>(false);
  const [justSaved, setJustSaved] = useState<boolean>(false);
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState<boolean>(false);
  const [folderBrowserOpen, setFolderBrowserOpen] = useState<boolean>(false);
  const [isSavingPath, setIsSavingPath] = useState<boolean>(false);

  // Network queuing & pacing refs for ultra-smooth responsiveness
  const inFlightRef = useRef(false);
  const pendingUpdateRef = useRef<any>(null);
  const throttleTimerRef = useRef<any>(null);
  const savedBannerTimerRef = useRef<any>(null);
  const lastSentTimeRef = useRef<number>(0);
  const controlsLockedRef = useRef<boolean>(controlsLocked);
  controlsLockedRef.current = controlsLocked;

  // Cancel any queued slider dispatch as soon as recording starts
  useEffect(() => {
    if (controlsLocked) {
      pendingUpdateRef.current = null;
      if (throttleTimerRef.current) {
        clearTimeout(throttleTimerRef.current);
        throttleTimerRef.current = null;
      }
    }
  }, [controlsLocked]);

  useEffect(() => {
    return () => {
      if (throttleTimerRef.current) clearTimeout(throttleTimerRef.current);
      if (savedBannerTimerRef.current) clearTimeout(savedBannerTimerRef.current);
    };
  }, []);

  // Sync internal state when external config loads or changes
  useEffect(() => {
    if (config) {
      if (typeof config.exposure === 'number') setExposure(normalizeExposureMs(config.exposure, 16));
      if (typeof config.gain === 'number') setGain(config.gain);
      if (typeof config.focus === 'number') setFocus(config.focus >= 0 ? config.focus : 120);
      if (typeof config.brightness === 'number') setBrightness(config.brightness);
      if (typeof config.contrast === 'number') setContrast(config.contrast);
      if (config.controlMode) setMode(config.controlMode);
    }
  }, [config?.id, config?.exposure, config?.gain, config?.focus, config?.brightness, config?.contrast, config?.controlMode]);

  // Actual network dispatch with in-flight queuing
  const dispatchToBackend = useCallback(async (payload: any) => {
    if (controlsLockedRef.current) {
      pendingUpdateRef.current = null;
      return;
    }
    if (inFlightRef.current) {
      pendingUpdateRef.current = payload;
      return;
    }
    inFlightRef.current = true;
    lastSentTimeRef.current = Date.now();
    setSyncStatus('adjusting');

    try {
      await cameraService.updateLiveControls(cameraId || config?.id, payload);
      setSyncStatus('synced');
    } catch (err: any) {
      if (err?.response?.status === 409) {
        onShowToast?.('info', 'Camera controls are locked while recording is active');
      } else {
        console.warn('[CameraImageAdjustments] Control send error:', err);
      }
      setSyncStatus('synced');
    } finally {
      inFlightRef.current = false;
      if (pendingUpdateRef.current && !controlsLockedRef.current) {
        const next = pendingUpdateRef.current;
        pendingUpdateRef.current = null;
        dispatchToBackend(next);
      } else {
        pendingUpdateRef.current = null;
      }
    }
  }, [cameraId, config?.id, onShowToast]);

  // Throttled schedule: immediate on first event, paced at ~40ms while dragging, guaranteed trailing
  const scheduleDispatch = useCallback((payload: any) => {
    if (controlsLockedRef.current) return;
    const now = Date.now();
    const elapsed = now - lastSentTimeRef.current;
    const THROTTLE_MS = 40;

    if (elapsed >= THROTTLE_MS && !inFlightRef.current) {
      if (throttleTimerRef.current) {
        clearTimeout(throttleTimerRef.current);
        throttleTimerRef.current = null;
      }
      dispatchToBackend(payload);
    } else {
      pendingUpdateRef.current = payload;
      if (!throttleTimerRef.current) {
        throttleTimerRef.current = setTimeout(() => {
          throttleTimerRef.current = null;
          if (pendingUpdateRef.current && !controlsLockedRef.current) {
            const next = pendingUpdateRef.current;
            pendingUpdateRef.current = null;
            dispatchToBackend(next);
          }
        }, Math.max(10, THROTTLE_MS - elapsed));
      }
    }
  }, [dispatchToBackend]);

  // Handler: Switch between Auto (Standard Stream) and Manual Modes
  const handleSwitchMode = async (newMode: 'auto' | 'manual') => {
    if (controlsLocked) return;
    setMode(newMode);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ controlMode: newMode });

    if (newMode === 'auto') {
      // Return to calibrated steady stream settings
      const defaultExp = 16;
      const defaultGain = 400;
      const defaultFocus = 120;
      const defaultB = 0;
      const defaultC = 50;

      setExposure(defaultExp);
      setGain(defaultGain);
      setFocus(defaultFocus);
      setBrightness(defaultB);
      setContrast(defaultC);

      onUpdateConfig?.({
        controlMode: 'auto',
        exposure: defaultExp,
        gain: defaultGain,
        focus: defaultFocus,
        brightness: defaultB,
        contrast: defaultC,
        autoExposure: false,
        autoFocus: false,
      });

      setSyncStatus('adjusting');
      await dispatchToBackend({
        control_mode: 'auto',
        exposure: defaultExp,
        gain: defaultGain,
        focus: defaultFocus,
        brightness: defaultB,
        contrast: defaultC,
        auto_exposure: false,
        auto_focus: false,
      });
    } else {
      const safeFocus = focus >= 0 ? focus : 120;
      // Immediately apply current manual slider values to hardware
      scheduleDispatch({
        control_mode: 'manual',
        exposure,
        gain,
        focus: safeFocus,
        brightness,
        contrast,
        auto_exposure: false,
        auto_focus: false,
      });
    }
  };

  // Handler: Change Exposure
  const handleExposureChange = (newExp: number) => {
    if (controlsLocked) return;
    const safeFocus = focus >= 0 ? focus : 120;
    setExposure(newExp);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ exposure: newExp, controlMode: 'manual' });
    scheduleDispatch({
      control_mode: 'manual',
      exposure: newExp,
      gain,
      focus: safeFocus,
      brightness,
      contrast,
      auto_exposure: false,
      auto_focus: false,
    });
  };

  // Handler: Change Gain (Sensor ISO)
  const handleGainChange = (newGain: number) => {
    if (controlsLocked) return;
    const safeFocus = focus >= 0 ? focus : 120;
    setGain(newGain);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ gain: newGain, iso: newGain, controlMode: 'manual' });
    scheduleDispatch({
      control_mode: 'manual',
      exposure,
      gain: newGain,
      focus: safeFocus,
      brightness,
      contrast,
      auto_exposure: false,
      auto_focus: false,
    });
  };

  // Handler: Change Focus (Lens Position)
  const handleFocusChange = (newFocus: number) => {
    if (controlsLocked) return;
    const safeFocus = newFocus >= 0 ? newFocus : 120;
    setFocus(safeFocus);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ focus: safeFocus, controlMode: 'manual' });
    scheduleDispatch({
      control_mode: 'manual',
      exposure,
      gain,
      focus: safeFocus,
      brightness,
      contrast,
      auto_exposure: false,
      auto_focus: false,
    });
  };

  // Handler: Change Brightness
  const handleBrightnessChange = (newB: number) => {
    if (controlsLocked) return;
    const safeFocus = focus >= 0 ? focus : 120;
    setBrightness(newB);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ brightness: newB, controlMode: 'manual' });
    scheduleDispatch({
      control_mode: 'manual',
      exposure,
      gain,
      focus: safeFocus,
      brightness: newB,
      contrast,
      auto_exposure: false,
      auto_focus: false,
    });
  };

  // Handler: Change Contrast
  const handleContrastChange = (newC: number) => {
    if (controlsLocked) return;
    const safeFocus = focus >= 0 ? focus : 120;
    setContrast(newC);
    setHasUnsavedChanges(true);
    setJustSaved(false);
    onUpdateConfig?.({ contrast: newC, controlMode: 'manual' });
    scheduleDispatch({
      control_mode: 'manual',
      exposure,
      gain,
      focus: safeFocus,
      brightness,
      contrast: newC,
      auto_exposure: false,
      auto_focus: false,
    });
  };

  // Handler: Save current camera controls to SQLite DB
  const handleSaveToDb = async () => {
    if (controlsLocked || isSavingToDb) return;
    setIsSavingToDb(true);
    try {
      const numericId = typeof (cameraId ?? config?.id) === 'number'
        ? Number(cameraId ?? config?.id)
        : (typeof (cameraId ?? config?.id) === 'string' && !Number.isNaN(Number(cameraId ?? config?.id))
          ? Number(cameraId ?? config?.id)
          : undefined);

      const safeFocus = focus >= 0 ? focus : 120;
      const res = await cameraService.saveCameraControls({
        camera_id: numericId,
        control_mode: mode,
        exposure: mode === 'auto' ? 16 : exposure,
        gain: mode === 'auto' ? 400 : gain,
        focus: mode === 'auto' ? 120 : safeFocus,
        brightness: mode === 'auto' ? 0 : brightness,
        contrast: mode === 'auto' ? 50 : contrast,
        auto_exposure: false,
        auto_focus: false,
      });

      if (res?.status === 'error') {
        throw new Error(res?.message || 'Failed to save camera settings');
      }

      const saved = res?.settings;
      const resolvedMode: 'auto' | 'manual' =
        saved?.control_mode === 'auto' || saved?.control_mode === 'manual' ? saved.control_mode : mode;
      const resolvedExp = normalizeExposureMs(saved?.exposure, resolvedMode === 'auto' ? 16 : exposure);
      const resolvedGain = typeof saved?.gain === 'number' ? saved.gain : (resolvedMode === 'auto' ? 400 : gain);
      const resolvedFocus = typeof saved?.focus === 'number' && saved.focus >= 0 ? saved.focus : (resolvedMode === 'auto' ? 120 : safeFocus);
      const resolvedB = typeof saved?.brightness === 'number' ? saved.brightness : (resolvedMode === 'auto' ? 0 : brightness);
      const resolvedC = typeof saved?.contrast === 'number' ? saved.contrast : (resolvedMode === 'auto' ? 50 : contrast);

      setMode(resolvedMode);
      setExposure(resolvedExp);
      setGain(resolvedGain);
      setFocus(resolvedFocus);
      setBrightness(resolvedB);
      setContrast(resolvedC);

      onUpdateConfig?.({
        id: res?.camera_id ?? config?.id,
        controlMode: resolvedMode,
        exposure: resolvedExp,
        gain: resolvedGain,
        iso: resolvedGain,
        focus: resolvedFocus,
        brightness: resolvedB,
        contrast: resolvedC,
        autoExposure: Boolean(saved?.auto_exposure ?? false),
        autoFocus: Boolean(saved?.auto_focus ?? false),
      });

      setHasUnsavedChanges(false);
      setJustSaved(true);
      if (savedBannerTimerRef.current) clearTimeout(savedBannerTimerRef.current);
      savedBannerTimerRef.current = setTimeout(() => setJustSaved(false), 2500);
      onShowToast?.('success', 'Camera settings saved to database');
    } catch (err: any) {
      const msg = err?.response?.data?.detail || err?.response?.data?.message || err?.message || 'Failed to save camera settings';
      onShowToast?.('error', msg);
    } finally {
      setIsSavingToDb(false);
    }
  };

  // Reset to saved database settings
  const handleResetDefaults = async () => {
    if (controlsLocked) return;
    if (throttleTimerRef.current) {
      clearTimeout(throttleTimerRef.current);
      throttleTimerRef.current = null;
    }
    pendingUpdateRef.current = null;

    const numericId = typeof (cameraId ?? config?.id) === 'number'
      ? Number(cameraId ?? config?.id)
      : (typeof (cameraId ?? config?.id) === 'string' && !Number.isNaN(Number(cameraId ?? config?.id))
        ? Number(cameraId ?? config?.id)
        : undefined);

    setSyncStatus('adjusting');
    try {
      const res = await cameraService.resetCameraControls(numericId);
      if (res?.status === 'error') {
        throw new Error(res?.message || 'Failed to reset camera settings');
      }

      const saved = res?.settings;
      const savedMode: 'auto' | 'manual' =
        saved?.control_mode === 'auto' || saved?.control_mode === 'manual'
          ? saved.control_mode
          : (config?.controlMode || 'manual');
      const savedExp = normalizeExposureMs(saved?.exposure ?? config?.exposure, 16);
      const savedGain = typeof saved?.gain === 'number' ? saved.gain : (typeof config?.gain === 'number' ? config.gain : 400);
      const savedFocus = typeof saved?.focus === 'number' && saved.focus >= 0
        ? saved.focus
        : (typeof config?.focus === 'number' && config.focus >= 0 ? config.focus : 120);
      const savedB = typeof saved?.brightness === 'number' ? saved.brightness : (typeof config?.brightness === 'number' ? config.brightness : 0);
      const savedC = typeof saved?.contrast === 'number' ? saved.contrast : (typeof config?.contrast === 'number' ? config.contrast : 50);
      const savedAE = typeof saved?.auto_exposure === 'boolean' ? saved.auto_exposure : Boolean(config?.autoExposure);
      const savedAF = typeof saved?.auto_focus === 'boolean' ? saved.auto_focus : Boolean(config?.autoFocus);

      setMode(savedMode);
      setExposure(savedExp);
      setGain(savedGain);
      setFocus(savedFocus);
      setBrightness(savedB);
      setContrast(savedC);
      setHasUnsavedChanges(false);
      setJustSaved(false);

      onUpdateConfig?.({
        id: res?.camera_id ?? config?.id,
        controlMode: savedMode,
        exposure: savedExp,
        gain: savedGain,
        iso: savedGain,
        focus: savedFocus,
        brightness: savedB,
        contrast: savedC,
        autoExposure: savedAE,
        autoFocus: savedAF,
      });

      setSyncStatus('synced');
      onShowToast?.('success', 'Camera settings reset to saved values');
    } catch (err: any) {
      setSyncStatus('synced');
      const msg = err?.response?.data?.detail || err?.response?.data?.message || err?.message || 'Failed to reset camera settings';
      onShowToast?.('error', msg);
    }
  };

  const persistOutputFolder = async (nextPath: string) => {
    const cleaned = nextPath.trim();
    const numericId = typeof (cameraId ?? config?.id) === 'number'
      ? Number(cameraId ?? config?.id)
      : (typeof (cameraId ?? config?.id) === 'string' && !Number.isNaN(Number(cameraId ?? config?.id))
        ? Number(cameraId ?? config?.id)
        : undefined);

    setIsSavingPath(true);
    try {
      if (numericId !== undefined) {
        await cameraService.updateCamera(numericId, { recording_video_path: cleaned });
        onUpdateConfig?.({ recordingVideoPath: cleaned });
      } else {
        const created = await cameraService.createCamera({
          name: config?.sourceName || 'OAK Camera',
          ip_address: config?.ipAddress || undefined,
          resolution: config?.resolution || '1920x1080',
          fps: config?.targetFps || 30,
          control_mode: mode,
          recording_video_path: cleaned,
        });
        onUpdateConfig?.({ id: created?.id ?? config?.id, recordingVideoPath: cleaned });
      }
      onShowToast?.(
        'success',
        cleaned ? `Save folder set: ${cleaned}` : 'Save folder reset to Desktop default'
      );
    } catch (err: any) {
      const msg = err?.response?.data?.detail || err?.message || 'Failed to update save folder';
      onShowToast?.('error', msg);
    } finally {
      setIsSavingPath(false);
    }
  };

  const handleBrowseFolder = async () => {
    if (controlsLocked || isSavingPath) return;
    const res = await pickSystemFolder(config?.recordingVideoPath);
    if (res.picked !== undefined) {
      await persistOutputFolder(res.picked);
    } else if (res.needsInAppBrowser) {
      setFolderBrowserOpen(true);
    }
  };

  const getSliderStyle = (val: number, min: number, max: number) => {
    const pct = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
    return {
      background: `linear-gradient(to right, var(--accent-pond) 0%, var(--accent-pond) ${pct}%, var(--border-color) ${pct}%, var(--border-color) 100%)`,
      accentColor: 'var(--accent-pond)',
    };
  };

  return (
    <div className="p-3 rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] shadow-md flex flex-col w-full shrink-0 overflow-hidden transition-all duration-200">
      {/* 1. Header & Live Sync / Lock Status */}
      <div className="flex items-center justify-between pb-2.5 border-b border-[var(--border-color)]">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-[var(--accent-pond)]" />
          <span className="font-semibold text-xs tracking-wider uppercase text-[var(--text-primary)]">
            Camera Settings
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {controlsLocked ? (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[9px] font-mono font-bold bg-amber-500/15 text-amber-600 dark:text-amber-400 border border-amber-500/30">
              <Lock className="w-2.5 h-2.5" />
              LOCKED • REC
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[9px] font-mono font-bold bg-[var(--accent-pond-subtle)] text-[var(--accent-pond)] border border-[var(--border-color)]">
              {isSavingToDb ? (
                <>
                  <Loader2 className="w-2.5 h-2.5 animate-spin" />
                  SAVING
                </>
              ) : syncStatus === 'adjusting' ? (
                <>
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse" />
                  APPLYING
                </>
              ) : (
                <>
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                  LIVE SYNC
                </>
              )}
            </span>
          )}

          {mode === 'manual' && (
            <button
              type="button"
              disabled={controlsLocked}
              onClick={handleResetDefaults}
              title={controlsLocked ? 'Locked while recording' : 'Reset to saved camera settings'}
              className="p-1 rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Recording Lock Notice */}
      {controlsLocked && (
        <div className="mt-2.5 px-2.5 py-1.5 rounded-xl bg-amber-500/10 border border-amber-500/30 flex items-center gap-2 text-[11px] text-amber-700 dark:text-amber-300">
          <Lock className="w-3.5 h-3.5 shrink-0" />
          <span className="leading-snug font-medium">
            Controls locked during recording so camera settings stay fixed.
          </span>
        </div>
      )}

      {/* 2. Mode Selector: Auto (Standard Stream) vs Manual */}
      <div className={`grid grid-cols-2 p-1 bg-[var(--bg-card-subtle)] rounded-xl border border-[var(--border-color)] mt-2.5 gap-1 items-center ${controlsLocked ? 'opacity-60' : ''}`}>
        <button
          type="button"
          disabled={controlsLocked}
          onClick={() => handleSwitchMode('auto')}
          title={controlsLocked ? 'Locked while recording' : 'Default steady stream: autofocus and autoexposure hunting are disabled for stable inspection'}
          className={`w-full py-1.5 px-2.5 rounded-lg text-xs font-bold transition-all flex items-center justify-center gap-1.5 select-none disabled:cursor-not-allowed ${mode === 'auto'
              ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)] cursor-pointer'
            }`}
        >
          <Zap className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">Auto (Stream)</span>
        </button>

        <button
          type="button"
          disabled={controlsLocked}
          onClick={() => handleSwitchMode('manual')}
          title={controlsLocked ? 'Locked while recording' : 'Open manual sliders to adjust focus, shutter speed, and sensor gain'}
          className={`w-full py-1.5 px-2.5 rounded-lg text-xs font-bold transition-all flex items-center justify-center gap-1.5 select-none disabled:cursor-not-allowed ${mode === 'manual'
              ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)] cursor-pointer'
            }`}
        >
          <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">Manual</span>
        </button>
      </div>

      {/* Save Output Folder (Recordings & Inference Results) */}
      <div className="mt-2.5 p-2 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] flex items-center justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">
            Output Folder
          </div>
          <div
            title={config?.recordingVideoPath || 'Default: Desktop/duck_recordings & Desktop/duck_inference_results'}
            className="text-[10px] font-mono text-[var(--text-primary)] truncate"
          >
            {config?.recordingVideoPath?.trim() ? config.recordingVideoPath : 'Default (Desktop)'}
          </div>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {config?.recordingVideoPath?.trim() && (
            <button
              type="button"
              disabled={controlsLocked || isSavingPath}
              onClick={() => persistOutputFolder('')}
              title="Reset to default Desktop folder"
              className="p-1.5 rounded-lg border border-[var(--border-color)] text-[var(--text-muted)] hover:text-rose-500 hover:border-rose-400 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <X className="w-3 h-3" />
            </button>
          )}
          <button
            type="button"
            disabled={controlsLocked || isSavingPath}
            onClick={handleBrowseFolder}
            title={controlsLocked ? 'Locked while recording' : 'Browse folder for recordings and inference results'}
            className="h-7 px-2 rounded-lg bg-[var(--accent-pond-subtle)] hover:bg-[var(--accent-pond)] text-[var(--accent-pond)] hover:text-white border border-[var(--border-color)] text-[10px] font-bold flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {isSavingPath ? <Loader2 className="w-3 h-3 animate-spin" /> : <FolderOpen className="w-3 h-3" />}
            <span>Browse</span>
          </button>
        </div>
      </div>

      {/* 3. Conditional Content: Auto (Default Stream) vs Manual Sliders */}
      {mode === 'auto' ? (
        /* AUTO MODE: Sliders are hidden. Clean, steady stream status card + Save option */
        <div className="mt-3 flex flex-col gap-2.5">
          <div className="p-3 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] flex items-start gap-2.5 transition-all">
            <CheckCircle2 className="w-4 h-4 text-emerald-500 mt-0.5 shrink-0" />
            <div className="flex flex-col gap-1 text-left">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-bold text-[var(--text-primary)]">Steady Stream Active</span>
                <span className="text-[9px] font-mono font-bold px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                  LOCKED
                </span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                Focus &amp; exposure are calibrated to factory standard. Continuous autofocus hunting and exposure flicker are disabled so moving tubes won&apos;t cause blur.
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={controlsLocked || isSavingToDb}
            onClick={handleSaveToDb}
            className={`w-full h-8 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-all shadow-xs cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${justSaved
                ? 'bg-emerald-600 text-white'
                : 'bg-[var(--btn-primary-bg)] hover:opacity-95 text-[var(--btn-primary-text)]'
              }`}
          >
            {isSavingToDb ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Saving to Database...
              </>
            ) : justSaved ? (
              <>
                <Check className="w-3.5 h-3.5" />
                Saved to Database
              </>
            ) : (
              <>
                <Save className="w-3.5 h-3.5" />
                Save Auto Settings{hasUnsavedChanges ? ' *' : ''}
              </>
            )}
          </button>
        </div>
      ) : (
        /* MANUAL MODE: Sliders are revealed for fine-tuning */
        <div className={`pt-3 flex flex-col gap-3 transition-all animate-fadeIn ${controlsLocked ? 'opacity-65' : ''}`}>
          {/* --- 1. SENSOR GAIN (ISO) --- */}
          <div className="flex flex-col gap-1.5 p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-amber-500" />
                <span className="text-xs font-bold text-[var(--text-primary)]">Sensor Gain</span>
              </div>
              <span className="font-mono text-xs font-bold text-amber-500 bg-amber-500/10 px-1.5 py-0.5 rounded">
                ISO {gain}
              </span>
            </div>
            <input
              type="range"
              min={100}
              max={1600}
              step={10}
              value={gain}
              disabled={controlsLocked}
              onChange={(e) => handleGainChange(parseInt(e.target.value, 10))}
              style={getSliderStyle(gain, 100, 1600)}
              className="w-full h-1.5 rounded cursor-pointer transition-all disabled:cursor-not-allowed"
            />
            <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
              <span>100 (Clean)</span>
              <span>400 (Standard)</span>
              <span>1600 (Max)</span>
            </div>
          </div>

          {/* --- 2. FOCUS (LENS POSITION) --- */}
          <div className="flex flex-col gap-1.5 p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Focus className="w-3.5 h-3.5 text-[var(--accent-pond)]" />
                <span className="text-xs font-bold text-[var(--text-primary)]">Focus Lens</span>
              </div>
              <span className="font-mono text-xs font-bold text-[var(--accent-pond)] bg-[var(--accent-pond-subtle)] px-1.5 py-0.5 rounded">
                {focus} / 255
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={255}
              step={1}
              value={focus}
              disabled={controlsLocked}
              onChange={(e) => handleFocusChange(parseInt(e.target.value, 10))}
              style={getSliderStyle(focus, 0, 255)}
              className="w-full h-1.5 rounded cursor-pointer transition-all disabled:cursor-not-allowed"
            />
            <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
              <span>0 (Far)</span>
              <span>120 (Standard)</span>
              <span>255 (Macro)</span>
            </div>
          </div>

          {/* --- 3. EXPOSURE (SHUTTER TIME) --- */}
          <div className="flex flex-col gap-1.5 p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Sun className="w-3.5 h-3.5 text-amber-500" />
                <span className="text-xs font-bold text-[var(--text-primary)]">Exposure Shutter</span>
              </div>
              <span className="font-mono text-xs font-bold text-[var(--accent-pond)] bg-[var(--accent-pond-subtle)] px-1.5 py-0.5 rounded">
                {exposure} ms
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={33}
              step={1}
              value={exposure}
              disabled={controlsLocked}
              onChange={(e) => handleExposureChange(parseInt(e.target.value, 10))}
              style={getSliderStyle(exposure, 1, 33)}
              className="w-full h-1.5 rounded cursor-pointer transition-all disabled:cursor-not-allowed"
            />
            <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
              <span>1 ms (Fast / Low Blur)</span>
              <span>16 ms (Standard)</span>
              <span>33 ms (Max Light)</span>
            </div>
          </div>

          {/* --- 4. TONE CONTROLS (Brightness & Contrast) --- */}
          <div className="flex flex-col gap-2 pt-2 border-t border-[var(--border-color)]">
            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
                <span>Brightness</span>
                <span className="font-mono text-xs font-bold text-[var(--text-primary)]">
                  {brightness > 0 ? `+${brightness}` : brightness}
                </span>
              </div>
              <input
                type="range"
                min={-50}
                max={50}
                value={brightness}
                disabled={controlsLocked}
                onChange={(e) => handleBrightnessChange(parseInt(e.target.value, 10))}
                style={getSliderStyle(brightness, -50, 50)}
                className="w-full h-1.5 rounded cursor-pointer transition-all disabled:cursor-not-allowed"
              />
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
                <span>Contrast</span>
                <span className="font-mono text-xs font-bold text-[var(--text-primary)]">
                  {contrast}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={contrast}
                disabled={controlsLocked}
                onChange={(e) => handleContrastChange(parseInt(e.target.value, 10))}
                style={getSliderStyle(contrast, 0, 100)}
                className="w-full h-1.5 rounded cursor-pointer transition-all disabled:cursor-not-allowed"
              />
            </div>
          </div>

          {/* --- 5. Save & Reset Actions --- */}
          <div className="pt-2 flex flex-col gap-2 border-t border-[var(--border-color)]">
            <button
              type="button"
              disabled={controlsLocked || isSavingToDb}
              onClick={handleSaveToDb}
              className={`w-full h-8 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-all shadow-xs cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${justSaved
                  ? 'bg-emerald-600 text-white'
                  : 'bg-[var(--btn-primary-bg)] hover:opacity-95 text-[var(--btn-primary-text)]'
                }`}
            >
              {isSavingToDb ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  Saving to Database...
                </>
              ) : justSaved ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  Saved to Database
                </>
              ) : (
                <>
                  <Save className="w-3.5 h-3.5" />
                  Save Camera Settings{hasUnsavedChanges ? ' *' : ''}
                </>
              )}
            </button>

            <button
              type="button"
              disabled={controlsLocked}
              onClick={handleResetDefaults}
              className="w-full h-7 rounded-xl border border-[var(--border-color)] hover:bg-[var(--btn-secondary-hover)] text-[var(--text-secondary)] text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset to Saved Settings
            </button>
          </div>
        </div>
      )}

      {/* Save Output Folder (Recordings & Inference Results) — visible in both Auto & Manual modes */}
      <div className="mt-3 pt-2.5 border-t border-[var(--border-color)] flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-[var(--text-secondary)]">Output Folder</span>
          <span className="text-[9px] font-mono text-[var(--text-muted)]">
            {config?.recordingVideoPath?.trim() ? 'Custom Path' : 'Desktop Default'}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <div
            title={config?.recordingVideoPath || 'Default (Desktop/duck_recordings & Desktop/duck_inference_results)'}
            className="flex-1 min-w-0 h-7 px-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)] flex items-center text-[10px] font-mono text-[var(--text-primary)]"
          >
            <span className="truncate">
              {config?.recordingVideoPath?.trim() || 'Default (Desktop)'}
            </span>
          </div>
          {config?.recordingVideoPath?.trim() && (
            <button
              type="button"
              disabled={controlsLocked || isSavingPath}
              onClick={() => persistOutputFolder('')}
              title="Reset output folder to Desktop default"
              className="h-7 px-1.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-rose-500 hover:border-rose-400 transition-colors cursor-pointer disabled:opacity-40 shrink-0"
            >
              <X className="w-3 h-3" />
            </button>
          )}
          <button
            type="button"
            disabled={controlsLocked || isSavingPath}
            onClick={handleBrowseFolder}
            title={controlsLocked ? 'Locked while recording' : 'Browse folder for recordings & inference results'}
            className="h-7 px-2.5 rounded-lg bg-[var(--btn-primary-bg)] hover:opacity-95 text-[var(--btn-primary-text)] text-[11px] font-semibold flex items-center gap-1 transition-all cursor-pointer disabled:opacity-40 shrink-0"
          >
            {isSavingPath ? <Loader2 className="w-3 h-3 animate-spin" /> : <FolderOpen className="w-3 h-3" />}
            <span>Browse</span>
          </button>
        </div>
      </div>

      <FolderBrowserModal
        isOpen={folderBrowserOpen}
        initialPath={config?.recordingVideoPath}
        onClose={() => setFolderBrowserOpen(false)}
        onSelect={(chosenPath) => persistOutputFolder(chosenPath)}
      />
    </div>
  );
};
