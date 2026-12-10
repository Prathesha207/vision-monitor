import React from 'react';
import type { DuckEntity } from '../../types';
import { playDuckQuackSound } from '../../utils/audio';

interface BoundingBoxOverlayProps {
  ducks: DuckEntity[];
  selectedDuckId: string | null;
  onSelectDuck: (id: string | null) => void;
  showAllBoxes: boolean;
  isHandPresent: boolean;
  isSceneAnomaly?: boolean;
  isCountMismatch?: boolean;
}

function outlineToSvgPath(outline: number[][][]): string {
  const segments: string[] = [];
  for (const poly of outline) {
    if (!Array.isArray(poly) || poly.length < 3) continue;
    let d = `M ${poly[0][0].toFixed(3)} ${poly[0][1].toFixed(3)}`;
    for (let i = 1; i < poly.length; i++) {
      d += ` L ${poly[i][0].toFixed(3)} ${poly[i][1].toFixed(3)}`;
    }
    d += ' Z';
    segments.push(d);
  }
  return segments.join(' ');
}

export const BoundingBoxOverlay: React.FC<BoundingBoxOverlayProps> = ({
  ducks,
  selectedDuckId,
  onSelectDuck,
  showAllBoxes,
  isHandPresent,
  isSceneAnomaly = false,
  isCountMismatch = false,
}) => {
  if (isHandPresent) return null;

  const visibleDucks = ducks
    .filter((duck) => {
      if (duck.species === 'Hand' || duck.handDetected) return false;
      const isMissing = duck.statusEvent === 'missing';
      // In "Anomalies Only" mode (showAllBoxes === false), ONLY show anomalous ducks (excess duck, missing duck, foreign toy, etc.)
      const isAnomalyDuck =
        !duck.provisional &&
        (duck.isAnomaly ||
          isMissing ||
          duck.species !== 'Duck' ||
          duck.statusEvent === 'added' ||
          duck.statusEvent === 'other_present');
      const isVisible = showAllBoxes || isAnomalyDuck;
      return (
        isVisible &&
        Number.isFinite(duck.x) &&
        Number.isFinite(duck.y) &&
        Number.isFinite(duck.width) &&
        Number.isFinite(duck.height) &&
        duck.width > 0 &&
        duck.height > 0
      );
    })
    .map((duck, idx) => {
      const isProvisional = duck.provisional;
      const isMissing = duck.statusEvent === 'missing';
      const isMissingOther = isMissing && duck.species === 'Unknown';
      const isFalseMask =
        !isProvisional &&
        (duck.statusEvent === 'false_mask' ||
          (duck as any).false_mask === true ||
          (duck as any).falseMask === true);
      const isExcess =
        !isProvisional &&
        (duck.statusEvent === 'excess' || (duck as any).excess === true);
      const isIndividualAnomaly =
        !isProvisional &&
        !isMissing &&
        (duck.isAnomaly || isFalseMask || isExcess || duck.species !== 'Duck');
      const isSelected = duck.id === selectedDuckId;

      // Default: Normal detected duck (Clean Emerald Green)
      let strokeColor = isSelected ? '#6ee7b7' : '#34d399';
      let fillColor = isSelected ? 'rgba(16, 185, 129, 0.42)' : 'rgba(16, 185, 129, 0.24)';
      let strokeDasharray: string | undefined;
      let borderColor = isSelected ? 'border-emerald-400' : 'border-emerald-400/80';
      let bgColor = isSelected ? 'bg-emerald-500/30' : 'bg-emerald-500/5';
      let bracketColor = 'border-emerald-300';
      let tagStyle = isSelected
        ? 'bg-emerald-950/95 text-emerald-200 border border-emerald-400 font-bold shadow-xs'
        : 'bg-black/75 text-emerald-300 border border-emerald-500/30';
      let glowColor = 'rgba(52,211,153,0.45)';

      if (isMissingOther) {
        strokeColor = isSelected ? '#fda4af' : '#fb7185';
        fillColor = isSelected ? 'rgba(244, 63, 94, 0.36)' : 'rgba(244, 63, 94, 0.24)';
        strokeDasharray = '6 4';
        borderColor = isSelected ? 'border-dashed border-rose-400' : 'border-dashed border-rose-500';
        bgColor = isSelected ? 'bg-rose-500/35 animate-pulse' : 'bg-rose-500/15 animate-pulse';
        bracketColor = 'border-rose-400';
        tagStyle = 'bg-rose-950/90 text-rose-200 border border-rose-500/80 font-bold shadow-xs';
        glowColor = 'rgba(244,63,94,0.45)';
      } else if (isMissing) {
        strokeColor = isSelected ? '#fbbf24' : '#f59e0b';
        fillColor = isSelected ? 'rgba(245, 158, 11, 0.36)' : 'rgba(245, 158, 11, 0.22)';
        strokeDasharray = '6 4';
        borderColor = isSelected ? 'border-dashed border-amber-400' : 'border-dashed border-amber-500';
        bgColor = isSelected ? 'bg-amber-500/35 animate-pulse' : 'bg-amber-500/15 animate-pulse';
        bracketColor = 'border-amber-400';
        tagStyle = 'bg-amber-950/90 text-amber-200 border border-amber-500/80 font-bold shadow-xs';
        glowColor = 'rgba(245,158,11,0.45)';
      } else if (isFalseMask) {
        strokeColor = isSelected ? '#fda4af' : '#f43f5e';
        fillColor = isSelected ? 'rgba(244, 63, 94, 0.44)' : 'rgba(244, 63, 94, 0.28)';
        borderColor = isSelected ? 'border-2 border-rose-400 animate-pulse' : 'border-2 border-rose-500 animate-pulse';
        bgColor = isSelected ? 'bg-rose-500/35 animate-pulse' : 'bg-rose-500/15 animate-pulse';
        bracketColor = 'border-rose-400';
        tagStyle = 'bg-rose-950/95 text-rose-200 border border-rose-400 font-bold shadow-md animate-pulse';
        glowColor = 'rgba(244,63,94,0.5)';
      } else if (isExcess) {
        strokeColor = isSelected ? '#fcd34d' : '#f59e0b';
        fillColor = isSelected ? 'rgba(245, 158, 11, 0.42)' : 'rgba(245, 158, 11, 0.28)';
        borderColor = isSelected ? 'border-2 border-amber-400' : 'border-2 border-amber-500';
        bgColor = isSelected ? 'bg-amber-500/35' : 'bg-amber-500/15';
        bracketColor = 'border-amber-400';
        tagStyle = 'bg-amber-950/95 text-amber-200 border border-amber-400 font-bold shadow-xs';
        glowColor = 'rgba(245,158,11,0.45)';
      } else if (isProvisional) {
        strokeColor = isSelected ? '#fde68a' : '#fbbf24';
        fillColor = isSelected ? 'rgba(251, 191, 36, 0.32)' : 'rgba(251, 191, 36, 0.18)';
        borderColor = isSelected ? 'border-amber-300' : 'border-amber-400/90';
        bgColor = isSelected ? 'bg-amber-500/30' : 'bg-amber-500/10';
        bracketColor = 'border-amber-300';
        tagStyle = 'bg-amber-950/90 text-amber-200 border border-amber-500/50';
        glowColor = 'rgba(251,191,36,0.4)';
      } else if (isIndividualAnomaly) {
        strokeColor = isSelected ? '#fda4af' : '#f43f5e';
        fillColor = isSelected ? 'rgba(244, 63, 94, 0.42)' : 'rgba(244, 63, 94, 0.28)';
        borderColor = isSelected ? 'border-rose-400' : 'border-rose-500';
        bgColor = isSelected ? 'bg-rose-500/30' : 'bg-rose-500/10';
        bracketColor = 'border-rose-400';
        tagStyle = 'bg-rose-950/90 text-rose-200 border border-rose-500/80 font-bold shadow-xs';
        glowColor = 'rgba(244,63,94,0.5)';
      }

      const maskPath = duck.outline && duck.outline.length > 0 ? outlineToSvgPath(duck.outline) : '';
      const hasMask = maskPath.length > 0;

      return {
        duck,
        idx,
        isProvisional,
        isMissing,
        isMissingOther,
        isFalseMask,
        isExcess,
        isIndividualAnomaly,
        isSelected,
        strokeColor,
        fillColor,
        strokeDasharray,
        borderColor,
        bgColor,
        bracketColor,
        tagStyle,
        glowColor,
        maskPath,
        hasMask,
      };
    });

  const handleToggleSelect = (duckId: string) => {
    playDuckQuackSound();
    onSelectDuck(duckId === selectedDuckId ? null : duckId);
  };

  return (
    <div className="absolute inset-0 w-full h-full pointer-events-none z-20">
      {/* Segmentation Mask Layer */}
      <svg
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        className="absolute inset-0 w-full h-full pointer-events-none"
      >
        {visibleDucks.map((item) => {
          if (!item.hasMask) return null;
          const { duck, idx, maskPath, fillColor, strokeColor, strokeDasharray, isSelected, isMissing, isFalseMask, glowColor } = item;
          return (
            <path
              key={`mask-${idx}-${duck.id}`}
              d={maskPath}
              fill={fillColor}
              stroke={strokeColor}
              strokeWidth={isSelected ? 2.5 : 1.75}
              strokeLinejoin="round"
              strokeLinecap="round"
              strokeDasharray={strokeDasharray}
              vectorEffect="non-scaling-stroke"
              role="button"
              tabIndex={0}
              aria-label={`Select duck ${duck.id}`}
              style={{
                outline: 'none',
                ...(isSelected ? { filter: `drop-shadow(0 0 6px ${glowColor})` } : {}),
              }}
              onClick={(e) => {
                e.stopPropagation();
                handleToggleSelect(duck.id);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.stopPropagation();
                  e.preventDefault();
                  handleToggleSelect(duck.id);
                }
              }}
              className={`outline-none focus:outline-none focus-visible:outline-none pointer-events-auto cursor-pointer transition-opacity duration-150 hover:opacity-95 ${
                isMissing || isFalseMask ? 'animate-pulse' : ''
              }`}
            />
          );
        })}
      </svg>

      {/* Labels & Rectangular Fallback (only draws box when mask outline is absent) */}
      {visibleDucks.map((item) => {
        const {
          duck,
          idx,
          isProvisional,
          isMissing,
          isMissingOther,
          isFalseMask,
          isExcess,
          isIndividualAnomaly,
          isSelected,
          borderColor,
          bgColor,
          bracketColor,
          tagStyle,
          glowColor,
          hasMask,
        } = item;

        const labelContent = isMissingOther ? (
          <span className="font-black text-rose-200">
            #{duck.id} NON-DUCK MISSING
          </span>
        ) : isMissing ? (
          <span className="font-black text-amber-200">
            #{duck.id} MISSING
          </span>
        ) : isProvisional ? (
          'WARMING_UP'
        ) : isFalseMask ? (
          <span className="font-black text-rose-200">
            #{duck.id} EXCESS MASK
          </span>
        ) : isExcess ? (
          <span className="font-black text-amber-200">
            #{duck.id} EXCESS DUCK
          </span>
        ) : isIndividualAnomaly ? (
          <span className="font-black text-rose-200">
            {duck.species === 'Duck'
              ? duck.statusEvent === 'added' || duck.id.startsWith('unbound') || duck.id.startsWith('extra')
                ? duck.id.startsWith('unbound') || duck.id.startsWith('extra')
                  ? 'EXCESS DUCK'
                  : `#${duck.id} EXCESS`
                : `#${duck.id}`
              : duck.species === 'Unknown'
                ? `#${duck.id} NON-DUCK`
                : duck.species}
          </span>
        ) : (
          `#${duck.id}`
        );

        if (hasMask) {
          const primaryRing =
            duck.outline && duck.outline.length > 0
              ? duck.outline.reduce((best, cur) => (cur.length > best.length ? cur : best), duck.outline[0])
              : null;
          let cx = duck.x + duck.width / 2;
          let cy = duck.y + duck.height / 2;
          if (primaryRing && primaryRing.length >= 3) {
            let sx = 0;
            let sy = 0;
            for (const pt of primaryRing) {
              sx += pt[0];
              sy += pt[1];
            }
            cx = sx / primaryRing.length;
            cy = sy / primaryRing.length;
          }
          const anchorLeft = Math.max(3, Math.min(97, cx));
          const anchorTop = Math.max(3, Math.min(97, cy));
          return (
            <button
              key={`tag-${idx}-${duck.id}`}
              type="button"
              aria-label={`Select duck ${duck.id}`}
              onClick={(e) => {
                e.stopPropagation();
                handleToggleSelect(duck.id);
              }}
              style={{
                left: `${anchorLeft}%`,
                top: `${anchorTop}%`,
              }}
              className={`absolute -translate-x-1/2 -translate-y-1/2 px-1.5 py-0.5 rounded-md text-[10px] font-mono font-semibold whitespace-nowrap flex items-center gap-1 backdrop-blur-xs opacity-90 pointer-events-auto cursor-pointer outline-none focus:outline-none focus-visible:ring-2 focus-visible:ring-white/80 transition-transform duration-150 hover:scale-105 hover:opacity-100 ${tagStyle}`}
            >
              <span>{labelContent}</span>
            </button>
          );
        }

        return (
          <div
            key={`bbox-${idx}-${duck.id}`}
            role="button"
            tabIndex={0}
            aria-label={`Select duck ${duck.id}`}
            onClick={(e) => {
              e.stopPropagation();
              handleToggleSelect(duck.id);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.stopPropagation();
                e.preventDefault();
                handleToggleSelect(duck.id);
              }
            }}
            style={{
              left: `${duck.x}%`,
              top: `${duck.y}%`,
              width: `${duck.width}%`,
              height: `${duck.height}%`,
              ...(isSelected ? { boxShadow: `0 0 12px ${glowColor}` } : {}),
            }}
            className={`absolute border rounded pointer-events-auto cursor-pointer outline-none focus:outline-none focus-visible:ring-2 focus-visible:ring-white/80 transition-colors duration-150 ${borderColor} ${bgColor}`}
          >
            <span className={`absolute -top-0.5 -left-0.5 w-1.5 h-1.5 border-t-2 border-l-2 ${bracketColor}`} />
            <span className={`absolute -top-0.5 -right-0.5 w-1.5 h-1.5 border-t-2 border-r-2 ${bracketColor}`} />
            <span className={`absolute -bottom-0.5 -left-0.5 w-1.5 h-1.5 border-b-2 border-l-2 ${bracketColor}`} />
            <span className={`absolute -bottom-0.5 -right-0.5 w-1.5 h-1.5 border-b-2 border-r-2 ${bracketColor}`} />

            <div
              className={`absolute -top-5 left-0 px-1.5 py-0.5 rounded text-[9px] font-mono font-medium whitespace-nowrap flex items-center gap-1 backdrop-blur-xs pointer-events-none ${tagStyle}`}
            >
              <span>{labelContent}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
};
