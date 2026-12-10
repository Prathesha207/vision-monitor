import { DuckEntity } from '../types';
import { useInferenceStore } from '../store/inferenceStore';

/**
 * Translates normalized TrayCounter 1.4.4 backend telemetry into frontend DuckEntity items.
 * Never re-derives anomaly verdicts; reflects exactly what TrayCounter returned.
 */
const lastKnownBBoxes = new Map<
  string,
  { x: number; y: number; width: number; height: number; outline?: number[][][] }
>();
const lastKnownThumbnails = new Map<string, string>();

export const resetBBoxCache = () => {
  lastKnownBBoxes.clear();
  lastKnownThumbnails.clear();
};

function normalizeOutline(rawOutline: unknown, vw: number, vh: number): number[][][] | undefined {
  if (!Array.isArray(rawOutline) || vw <= 0 || vh <= 0) return undefined;
  const polys: number[][][] = [];
  for (const poly of rawOutline) {
    if (!Array.isArray(poly) || poly.length < 3) continue;
    const pts: number[][] = [];
    for (const pt of poly) {
      if (Array.isArray(pt) && pt.length >= 2 && Number.isFinite(pt[0]) && Number.isFinite(pt[1])) {
        pts.push([(pt[0] / vw) * 100, (pt[1] / vh) * 100]);
      }
    }
    if (pts.length >= 3) {
      polys.push(pts);
    }
  }
  return polys.length > 0 ? polys : undefined;
}

function toImageDataUri(src: unknown): string | undefined {
  if (typeof src !== 'string' || !src) return undefined;
  return src.startsWith('data:image') ? src : `data:image/jpeg;base64,${src}`;
}

function bboxFromOutlineOrCenter(d: any): [number, number, number, number] | undefined {
  const existing = d.bbox || d.box;
  if (Array.isArray(existing) && existing.length === 4) {
    return existing as [number, number, number, number];
  }
  const outline = d.outline;
  if (Array.isArray(outline)) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const poly of outline) {
      if (!Array.isArray(poly)) continue;
      for (const pt of poly) {
        if (Array.isArray(pt) && pt.length >= 2 && Number.isFinite(pt[0]) && Number.isFinite(pt[1])) {
          if (pt[0] < minX) minX = pt[0];
          if (pt[1] < minY) minY = pt[1];
          if (pt[0] > maxX) maxX = pt[0];
          if (pt[1] > maxY) maxY = pt[1];
        }
      }
    }
    if (Number.isFinite(minX) && Number.isFinite(minY)) {
      return [minX, minY, maxX, maxY];
    }
  }
  const c = d.center;
  if (Array.isArray(c) && c.length >= 2 && Number.isFinite(c[0]) && Number.isFinite(c[1])) {
    return [c[0] - 20, c[1] - 20, c[0] + 20, c[1] + 20];
  }
  return undefined;
}

function getAllThumbnails(data: any): any[] {
  let rawDataThumbs: any[] = [];
  if (Array.isArray(data.thumbnails)) {
    rawDataThumbs = data.thumbnails
      .filter((t: any) => t && t.id !== undefined && t.id !== null)
      .map((t: any) => ({ ...t, thumbnail: toImageDataUri(t.thumbnail) }));
  } else if (data.thumbnails && typeof data.thumbnails === 'object') {
    rawDataThumbs = Object.entries(data.thumbnails)
      .filter(([, b64]) => typeof b64 === 'string' && b64.length > 0)
      .map(([tid, b64]) => ({ id: tid, thumbnail: toImageDataUri(b64) }));
  }

  const storeThumbs = Array.isArray(useInferenceStore.getState().stats?.thumbnails)
    ? useInferenceStore.getState().stats.thumbnails
    : [];

  const mergedById = new Map<string, any>();
  [...storeThumbs, ...rawDataThumbs].forEach((t: any) => {
    if (!t || t.id === undefined || t.id === null) return;
    const key = String(t.id);
    const uri = toImageDataUri(t.thumbnail);
    const prev = mergedById.get(key);
    if (uri) {
      lastKnownThumbnails.set(key, uri);
      mergedById.set(key, { ...prev, ...t, thumbnail: uri });
    } else if (prev) {
      mergedById.set(key, { ...prev, ...t, thumbnail: prev.thumbnail });
    }
  });

  if (Array.isArray(data.id_events)) {
    data.id_events.forEach((ev: any) => {
      if (!ev || ev.type === 'missing' || ev.type === 'sudden_jump' || !ev.thumbnails) return;
      Object.entries(ev.thumbnails).forEach(([tid, src]) => {
        const uri = toImageDataUri(src);
        if (uri) {
          const key = String(tid);
          lastKnownThumbnails.set(key, uri);
          const prev = mergedById.get(key);
          mergedById.set(key, { ...prev, id: prev?.id ?? tid, thumbnail: uri });
        }
      });
    });
  }

  return Array.from(mergedById.values());
}

function findThumb(allThumbnails: any[], id: string, preferOther?: boolean): string | undefined {
  const thumbObj = allThumbnails.slice().reverse().find((t: any) => {
    const idMatches = String(t.id) === id || Number(t.id) === Number(id);
    if (!idMatches) return false;
    if (preferOther === undefined || !t.event) return true;
    return preferOther ? t.event === 'other_present' : t.event !== 'other_present';
  });
  return thumbObj?.thumbnail || lastKnownThumbnails.get(id);
}

export const mapDetectionsToDucks = (
  data: any,
  vw: number,
  vh: number,
  _fallbackExpected?: number
): DuckEntity[] => {
  const incomingDucks: DuckEntity[] = [];
  const addedSet = new Set<string>((data.added_ids || []).map(String));
  const missingSet = new Set<string>((data.missing_ids || []).map(String));
  const missingOtherSet = new Set<string>((data.missing_other_ids || []).map(String));
  const excessSet = new Set<string>((data.excess_ids || []).map(String));
  const otherSet = new Set<string>((data.other_ids || []).map(String));

  const maskAnomalies = Array.isArray(data.mask_anomalies) ? data.mask_anomalies : [];
  const falseMaskSet = new Set<string>(
    maskAnomalies.filter((m: any) => m.type === 'false_mask').flatMap((m: any) => m.ids || []).map(String)
  );
  const maskMissingSet = new Set<string>(
    maskAnomalies.filter((m: any) => m.type === 'mask_missing').flatMap((m: any) => m.ids || []).map(String)
  );

  const isWarmingUp = data.status === 'WARMING' || data.state === 'start' || data.anchor_locked === false;
  const allThumbnails = getAllThumbnails(data);
  const seenIds = new Set<string>();
  const rawItems = Array.isArray(data.detections)
    ? data.detections
    : (Array.isArray(data.toys) ? data.toys : []);

  if (rawItems.length > 0) {
    rawItems.forEach((d: any, idx: number) => {
      const box = bboxFromOutlineOrCenter(d);
      let px = 0, py = 0, pw = 0, ph = 0;
      if (Array.isArray(box) && box.length === 4) {
        px = (box[0] / vw) * 100;
        py = (box[1] / vh) * 100;
        pw = ((box[2] - box[0]) / vw) * 100;
        ph = ((box[3] - box[1]) / vh) * 100;
      }

      const sp = String(d.kind || d.class_name || d.species || '').toLowerCase();
      const isHand = sp === 'hand';
      const hasLockedId = d.id !== null && d.id !== undefined && Number(d.id) > 0;
      const rawId = hasLockedId ? String(d.id) : `prov-${idx + 1}`;
      const isOther = !isHand && (otherSet.has(rawId) || missingOtherSet.has(rawId) || (sp !== 'duck' && sp !== ''));
      const isDuck = !isHand && !isOther;

      const isProvisional = isWarmingUp || d.provisional === true;
      const displayId = rawId;

      if (seenIds.has(displayId)) return;
      seenIds.add(displayId);

      const normalizedOutline = normalizeOutline(d.outline, vw, vh);
      let activeOutline = normalizedOutline;

      const isMissing = !isProvisional && (missingSet.has(rawId) || missingOtherSet.has(rawId));
      if (pw > 0 && ph > 0 && px >= 0 && py >= 0) {
        lastKnownBBoxes.set(displayId, {
          x: px,
          y: py,
          width: pw,
          height: ph,
          outline: normalizedOutline ?? lastKnownBBoxes.get(displayId)?.outline,
        });
      } else if (isMissing) {
        const cached = lastKnownBBoxes.get(displayId);
        if (cached) {
          px = cached.x;
          py = cached.y;
          pw = cached.width;
          ph = cached.height;
          activeOutline = activeOutline ?? cached.outline;
        }
      }

      const isExcess = !isProvisional && (d.excess === true || excessSet.has(rawId));
      const isFalseMask = !isProvisional && (d.false_mask === true || falseMaskSet.has(rawId));
      const isMaskMissing = !isProvisional && (d.mask_anomaly === 'mask_missing' || maskMissingSet.has(rawId));

      let eventStatus: DuckEntity['statusEvent'] = undefined;
      if (isMissing) eventStatus = 'missing';
      else if (isFalseMask) eventStatus = 'false_mask';
      else if (isMaskMissing) eventStatus = 'mask_missing';
      else if (isExcess) eventStatus = 'excess';
      else if (isOther || otherSet.has(rawId)) eventStatus = 'other_present';
      else if (addedSet.has(rawId)) eventStatus = 'added';
      else if (!isProvisional) eventStatus = 'confirmed';

      const isAnomaly = !isProvisional && (
        isOther || isExcess || isFalseMask || isMaskMissing || isMissing || d.isAnomaly === true
      );

      const resolvedThumb =
        toImageDataUri(d.thumbnail) ||
        findThumb(allThumbnails, rawId, isOther) ||
        lastKnownThumbnails.get(displayId) ||
        lastKnownThumbnails.get(rawId);
      if (resolvedThumb) {
        lastKnownThumbnails.set(displayId, resolvedThumb);
      }

      incomingDucks.push({
        id: displayId,
        species: isHand ? 'Hand' : isDuck ? 'Duck' : 'Unknown',
        confidence: typeof d.confidence === 'number' ? d.confidence : 0,
        x: px,
        y: py,
        width: pw,
        height: ph,
        outline: activeOutline,
        vx: 0,
        vy: 0,
        heading: 0,
        isAnomaly,
        thumbnail: resolvedThumb,
        provisional: isProvisional,
        statusEvent: isHand ? 'hand_present' : eventStatus,
        handDetected: isHand,
        excess: isExcess,
        false_mask: isFalseMask,
        falseMask: isFalseMask,
        mask_anomaly: isFalseMask ? 'false_mask' : isMaskMissing ? 'mask_missing' : undefined,
        maskAnomaly: isFalseMask ? 'false_mask' : isMaskMissing ? 'mask_missing' : undefined,
      });
    });
  }

  // Inject missing ducks and missing non-ducks reported for this frame with their last known position/outline
  if (!isWarmingUp) {
    const injectMissing = (idStr: string, isMissingOther: boolean) => {
      const existing = incomingDucks.find((d) => d.id === idStr);
      const cached = lastKnownBBoxes.get(idStr);
      if (existing) {
        existing.statusEvent = 'missing';
        existing.isAnomaly = true;
        if (isMissingOther) existing.species = 'Unknown';
        if ((existing.width <= 0 || existing.height <= 0 || existing.x < 0) && cached) {
          existing.x = cached.x;
          existing.y = cached.y;
          existing.width = cached.width;
          existing.height = cached.height;
          existing.outline = existing.outline ?? cached.outline;
        }
        return;
      }

      incomingDucks.push({
        id: idStr,
        species: isMissingOther ? 'Unknown' : 'Duck',
        confidence: 0,
        x: cached ? cached.x : -100,
        y: cached ? cached.y : -100,
        width: cached ? cached.width : 0,
        height: cached ? cached.height : 0,
        outline: cached?.outline,
        vx: 0,
        vy: 0,
        heading: 0,
        isAnomaly: true,
        thumbnail: findThumb(allThumbnails, idStr, isMissingOther) || lastKnownThumbnails.get(idStr),
        provisional: false,
        statusEvent: 'missing',
      });
    };

    missingSet.forEach((id) => injectMissing(id, false));
    missingOtherSet.forEach((id) => injectMissing(id, true));

    // Inject or flag mask anomalies (e.g. mask_missing) if enabled in config.yaml
    maskAnomalies.forEach((m: any) => {
      const box = m.box;
      if (!Array.isArray(box) || box.length !== 4) return;
      (Array.isArray(m.ids) ? m.ids : []).forEach((idNum: any) => {
        const idStr = String(idNum);
        const existing = incomingDucks.find((d) => d.id === idStr);
        if (existing) {
          existing.isAnomaly = true;
          existing.statusEvent = m.type === 'false_mask' ? 'false_mask' : 'mask_missing';
          existing.false_mask = m.type === 'false_mask';
          existing.falseMask = m.type === 'false_mask';
          existing.mask_anomaly = m.type;
          existing.maskAnomaly = m.type;
          return;
        }
        incomingDucks.push({
          id: idStr,
          species: otherSet.has(idStr) ? 'Unknown' : 'Duck',
          confidence: 0,
          x: (box[0] / vw) * 100,
          y: (box[1] / vh) * 100,
          width: ((box[2] - box[0]) / vw) * 100,
          height: ((box[3] - box[1]) / vh) * 100,
          vx: 0,
          vy: 0,
          heading: 0,
          isAnomaly: true,
          thumbnail: findThumb(allThumbnails, idStr),
          provisional: false,
          statusEvent: m.type === 'false_mask' ? 'false_mask' : 'mask_missing',
          false_mask: m.type === 'false_mask',
          falseMask: m.type === 'false_mask',
          mask_anomaly: m.type,
          maskAnomaly: m.type,
        });
      });
    });

    // Preserve gallery cards for tracked session toys when a mask momentarily flickers
    if (!isWarmingUp || data.status === 'NORMAL' || data.status === 'ANOMALY') {
      allThumbnails.forEach((t: any) => {
        const idStr = String(t.id).replace(/^other-/, '');
        if (incomingDucks.some((d) => d.id === idStr)) return;
        const isOtherThumb = t.event === 'other_present' || otherSet.has(idStr);
        const isExcess = excessSet.has(idStr);
        const isAdded = addedSet.has(idStr);
        incomingDucks.push({
          id: idStr,
          species: isOtherThumb ? 'Unknown' : 'Duck',
          confidence: 0,
          x: -100,
          y: -100,
          width: 0,
          height: 0,
          vx: 0,
          vy: 0,
          heading: 0,
          isAnomaly: isOtherThumb || isExcess,
          thumbnail: toImageDataUri(t.thumbnail) || lastKnownThumbnails.get(idStr),
          provisional: false,
          statusEvent: isExcess ? 'excess' : isOtherThumb ? 'other_present' : isAdded ? 'added' : 'confirmed',
          excess: isExcess,
        });
      });
    }
  }

  return incomingDucks;
};
