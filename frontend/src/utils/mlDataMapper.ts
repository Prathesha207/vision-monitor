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

function getAllThumbnails(data: any): any[] {
  const rawDataThumbs = Array.isArray(data.thumbnails) ? data.thumbnails : [];
  const storeThumbs = Array.isArray(useInferenceStore.getState().stats?.thumbnails)
    ? useInferenceStore.getState().stats.thumbnails
    : [];
  const allThumbnails = rawDataThumbs.length >= storeThumbs.length ? rawDataThumbs : storeThumbs;

  allThumbnails.forEach((t: any) => {
    if (t && t.id !== undefined && t.id !== null && t.thumbnail) {
      lastKnownThumbnails.set(String(t.id), t.thumbnail);
    }
  });

  if (Array.isArray(data.id_events)) {
    data.id_events.forEach((ev: any) => {
      if (!ev || ev.type === 'missing' || ev.type === 'sudden_jump' || !ev.thumbnails) return;
      Object.entries(ev.thumbnails).forEach(([tid, src]) => {
        if (typeof src === 'string' && src) {
          lastKnownThumbnails.set(String(tid), src);
        }
      });
    });
  }

  return allThumbnails;
}

function findThumb(allThumbnails: any[], id: string, preferOther?: boolean): string | undefined {
  const thumbObj = allThumbnails.slice().reverse().find((t: any) => {
    const idMatches = String(t.id) === id || Number(t.id) === Number(id);
    if (!idMatches) return false;
    if (preferOther === undefined) return true;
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

  const isWarmingUp = data.status === 'WARMING' || !data.anchor_locked;
  const allThumbnails = getAllThumbnails(data);
  const seenIds = new Set<string>();

  if (Array.isArray(data.detections)) {
    data.detections.forEach((d: any, idx: number) => {
      const box = d.bbox || d.box;
      let px = 0, py = 0, pw = 0, ph = 0;
      if (Array.isArray(box) && box.length === 4) {
        px = (box[0] / vw) * 100;
        py = (box[1] / vh) * 100;
        pw = ((box[2] - box[0]) / vw) * 100;
        ph = ((box[3] - box[1]) / vh) * 100;
      }

      const sp = String(d.class_name || d.species || '').toLowerCase();
      const isDuck = sp === 'duck' || sp === '';
      const isHand = sp === 'hand';
      const isOther = !isDuck && !isHand;

      const isProvisional = isWarmingUp || d.provisional === true;
      const hasLockedId = d.id !== null && d.id !== undefined && Number(d.id) > 0;
      const rawId = hasLockedId ? String(d.id) : `prov-${idx + 1}`;
      const displayId = isOther ? `other-${rawId}` : rawId;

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

      const resolvedThumb = d.thumbnail || findThumb(allThumbnails, rawId, isOther) || lastKnownThumbnails.get(displayId);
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
      const otherPrefixed = `other-${idStr}`;
      const existing = incomingDucks.find((d) => d.id === idStr || d.id === otherPrefixed);
      const cached = lastKnownBBoxes.get(idStr) ?? lastKnownBBoxes.get(otherPrefixed);
      if (existing) {
        existing.statusEvent = 'missing';
        existing.isAnomaly = true;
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
        thumbnail: findThumb(allThumbnails, idStr) || lastKnownThumbnails.get(otherPrefixed),
        provisional: false,
        statusEvent: 'missing',
      });
    };

    missingSet.forEach((id) => injectMissing(id, false));
    missingOtherSet.forEach((id) => injectMissing(id, true));

    // Inject mask anomalies (e.g. mask_missing) if enabled in config.yaml
    maskAnomalies.forEach((m: any) => {
      const box = m.box;
      if (!Array.isArray(box) || box.length !== 4) return;
      (Array.isArray(m.ids) ? m.ids : []).forEach((idNum: any) => {
        const idStr = String(idNum);
        if (incomingDucks.some((d) => d.id === idStr)) return;
        incomingDucks.push({
          id: idStr,
          species: 'Duck',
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

    // Preserve gallery cards for tracked session ducks when a mask momentarily flickers
    if (data.anchor_locked || data.status === 'NORMAL') {
      allThumbnails.forEach((t: any) => {
        const idStr = String(t.id);
        if (incomingDucks.some((d) => d.id === idStr)) return;
        if (t.event === 'other_present' || idStr.startsWith('other-')) return;
        const isExcess = excessSet.has(idStr);
        incomingDucks.push({
          id: idStr,
          species: 'Duck',
          confidence: 0,
          x: -100,
          y: -100,
          width: 0,
          height: 0,
          vx: 0,
          vy: 0,
          heading: 0,
          isAnomaly: isExcess,
          thumbnail: t.thumbnail || lastKnownThumbnails.get(idStr),
          provisional: false,
          statusEvent: isExcess ? 'excess' : 'confirmed',
          excess: isExcess,
        });
      });
    }
  }

  return incomingDucks;
};
