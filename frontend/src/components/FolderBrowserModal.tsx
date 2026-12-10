import React, { useState, useEffect, useCallback } from 'react';
import {
  Folder,
  FolderOpen,
  FolderPlus,
  ArrowUp,
  Check,
  HardDrive,
  Loader2,
  RotateCcw,
} from 'lucide-react';
import { Modal, Button } from './ui';
import { cameraService } from './service/cameraService';

export async function pickSystemFolder(
  defaultPath?: string
): Promise<{ picked?: string; cancelled?: boolean; needsInAppBrowser?: boolean }> {
  const api = typeof window !== 'undefined' ? (window as any).electronAPI : undefined;
  if (api && typeof api.selectFolder === 'function') {
    try {
      const selected = await api.selectFolder(defaultPath || undefined);
      if (typeof selected === 'string' && selected.trim()) {
        return { picked: selected.trim() };
      }
      return { cancelled: true };
    } catch (err) {
      console.warn('[FolderPicker] Native dialog failed, falling back to in-app browser:', err);
    }
  }
  return { needsInAppBrowser: true };
}

interface FolderBrowserModalProps {
  isOpen: boolean;
  initialPath?: string;
  onClose: () => void;
  onSelect: (selectedPath: string) => void;
}

export const FolderBrowserModal: React.FC<FolderBrowserModalProps> = ({
  isOpen,
  initialPath,
  onClose,
  onSelect,
}) => {
  const [currentPath, setCurrentPath] = useState<string>('');
  const [pathInput, setPathInput] = useState<string>('');
  const [parentPath, setParentPath] = useState<string | null>(null);
  const [defaultPath, setDefaultPath] = useState<string>('');
  const [roots, setRoots] = useState<Array<{ label: string; path: string }>>([]);
  const [directories, setDirectories] = useState<Array<{ name: string; path: string }>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [creatingFolder, setCreatingFolder] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const [creatingBusy, setCreatingBusy] = useState(false);

  const loadDirectory = useCallback(async (targetPath?: string) => {
    setLoading(true);
    setError(null);
    try {
      const data = await cameraService.browseFolders(targetPath);
      setCurrentPath(data.current_path || '');
      setPathInput(data.current_path || '');
      setParentPath(data.parent_path ?? null);
      setDefaultPath(data.default_path || '');
      setRoots(Array.isArray(data.roots) ? data.roots : []);
      setDirectories(Array.isArray(data.directories) ? data.directories : []);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Unable to list folder contents');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!isOpen) {
      setCreatingFolder(false);
      setNewFolderName('');
      setError(null);
      return;
    }
    loadDirectory(initialPath?.trim() || undefined);
  }, [isOpen, initialPath, loadDirectory]);

  const handleCreateFolder = async () => {
    const trimmed = newFolderName.trim();
    if (!trimmed || !currentPath || creatingBusy) return;
    setCreatingBusy(true);
    setError(null);
    try {
      const res = await cameraService.createFolder(currentPath, trimmed);
      setCreatingFolder(false);
      setNewFolderName('');
      await loadDirectory(res.path || currentPath);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Failed to create folder');
    } finally {
      setCreatingBusy(false);
    }
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      maxWidth="lg"
      icon={<FolderOpen className="w-4 h-4 text-[var(--accent-pond)]" />}
      title="Select Output Folder"
      description="Choose folder to save camera recordings and inference results"
      footer={
        <div className="flex items-center justify-between w-full gap-2">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              onSelect('');
              onClose();
            }}
            title={defaultPath ? `Use default (${defaultPath})` : 'Use Desktop default'}
            className="h-7 text-xs text-[var(--text-secondary)]"
          >
            <RotateCcw className="w-3 h-3 mr-1" />
            Use Default (Desktop)
          </Button>
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" onClick={onClose} className="h-7 text-xs">
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!currentPath || loading}
              onClick={() => {
                onSelect(currentPath);
                onClose();
              }}
              icon={<Check className="w-3.5 h-3.5" />}
              className="h-7 text-xs"
            >
              Select This Folder
            </Button>
          </div>
        </div>
      }
    >
      <div className="space-y-2.5">
        {/* Quick Roots (Windows drives / Ubuntu /, Home, Desktop, /media) */}
        {roots.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {roots.map((r) => {
              const active = currentPath === r.path;
              return (
                <button
                  key={r.path}
                  type="button"
                  onClick={() => loadDirectory(r.path)}
                  className={`px-2 py-1 rounded-lg text-[11px] font-semibold border flex items-center gap-1 transition-all cursor-pointer ${
                    active
                      ? 'bg-[var(--accent-pond)] text-white border-[var(--accent-pond)]'
                      : 'bg-[var(--bg-card-subtle)] text-[var(--text-secondary)] border-[var(--border-color)] hover:text-[var(--text-primary)] hover:border-[var(--accent-pond)]'
                  }`}
                >
                  <HardDrive className="w-3 h-3 shrink-0" />
                  <span>{r.label}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Current Path Navigation + New Folder */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={!parentPath || loading}
            onClick={() => parentPath && loadDirectory(parentPath)}
            title="Go to parent folder"
            className="h-8 px-2.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer flex items-center gap-1 text-xs font-semibold shrink-0"
          >
            <ArrowUp className="w-3.5 h-3.5" />
            Up
          </button>

          <input
            type="text"
            value={pathInput}
            onChange={(e) => setPathInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && pathInput.trim()) {
                loadDirectory(pathInput.trim());
              }
            }}
            placeholder="Enter folder path..."
            className="flex-1 h-8 px-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-xs font-mono text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent-pond)]"
          />

          <button
            type="button"
            disabled={loading || !pathInput.trim()}
            onClick={() => pathInput.trim() && loadDirectory(pathInput.trim())}
            className="h-8 px-2.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card-subtle)] text-[var(--text-primary)] hover:border-[var(--accent-pond)] text-xs font-semibold cursor-pointer disabled:opacity-40 shrink-0"
          >
            Go
          </button>

          <button
            type="button"
            disabled={loading || !currentPath}
            onClick={() => {
              setCreatingFolder((v) => !v);
              setNewFolderName('');
            }}
            title="Create new subfolder"
            className="h-8 px-2.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card)] text-[var(--text-secondary)] hover:text-[var(--accent-pond)] hover:border-[var(--accent-pond)] cursor-pointer flex items-center gap-1 text-xs font-semibold shrink-0"
          >
            <FolderPlus className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Inline New Folder Creator */}
        {creatingFolder && (
          <div className="flex items-center gap-1.5 p-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
            <input
              type="text"
              autoFocus
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleCreateFolder();
                if (e.key === 'Escape') setCreatingFolder(false);
              }}
              placeholder="New folder name (e.g. duck_outputs)"
              className="flex-1 h-7 px-2 rounded-md bg-[var(--bg-card)] border border-[var(--border-color)] text-xs text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent-pond)]"
            />
            <Button
              variant="primary"
              size="sm"
              disabled={!newFolderName.trim() || creatingBusy}
              onClick={handleCreateFolder}
              className="h-7 px-2.5 text-xs"
            >
              {creatingBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : 'Create'}
            </Button>
          </div>
        )}

        {error && (
          <div className="px-2.5 py-1.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-500">
            {error}
          </div>
        )}

        {/* Directory Listing */}
        <div className="h-56 overflow-y-auto rounded-xl border border-[var(--border-color)] bg-[var(--bg-card-subtle)] divide-y divide-[var(--border-color)]/50">
          {loading ? (
            <div className="h-full flex items-center justify-center gap-2 text-xs text-[var(--text-muted)]">
              <Loader2 className="w-4 h-4 animate-spin text-[var(--accent-pond)]" />
              Loading folders...
            </div>
          ) : directories.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-xs text-[var(--text-muted)] px-4 text-center">
              <span>No subfolders inside this directory.</span>
              <span className="text-[11px] mt-1">Click &quot;Select This Folder&quot; to save here, or create a subfolder.</span>
            </div>
          ) : (
            directories.map((dir) => (
              <button
                key={dir.path}
                type="button"
                onClick={() => loadDirectory(dir.path)}
                className="w-full px-3 py-2 flex items-center gap-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--accent-pond-subtle)] transition-colors cursor-pointer"
              >
                <Folder className="w-3.5 h-3.5 text-[var(--accent-pond)] shrink-0" />
                <span className="truncate font-medium">{dir.name}</span>
              </button>
            ))
          )}
        </div>

        <p className="text-[10px] text-[var(--text-muted)] font-mono truncate">
          Files will be saved under: {currentPath ? `${currentPath}/duck_recordings` : 'Desktop/duck_recordings'} &amp; {currentPath ? `${currentPath}/duck_inference_results` : 'Desktop/duck_inference_results'}
        </p>
      </div>
    </Modal>
  );
};
