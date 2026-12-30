import React, { useMemo } from 'react';
import { StyleSheet } from 'react-native';
import { Canvas, Path, RoundedRect, Skia, Text, matchFont } from '@shopify/react-native-skia';
import type { TrackOverlayItem } from '../types/models';

interface ArOverlayCanvasProps {
  width: number;
  height: number;
  items: TrackOverlayItem[];
}

/**
 * GPU-accelerated AR overlay rendered via Skia (polygons + tier-colored price pills).
 */
export const ArOverlayCanvas: React.FC<ArOverlayCanvasProps> = ({ width, height, items }) => {
  const font = useMemo(() => matchFont({ fontSize: 13, fontWeight: '700' }), []);

  return (
    <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
      {items.map((item) => {
        const c = item.corners;
        if (c.length < 8) return null;
        const p = Skia.Path.Make();
        p.moveTo(c[0]! * width, c[1]! * height);
        p.lineTo(c[2]! * width, c[3]! * height);
        p.lineTo(c[4]! * width, c[5]! * height);
        p.lineTo(c[6]! * width, c[7]! * height);
        p.close();

        const cx = ((c[0]! + c[2]! + c[4]! + c[6]!) / 4) * width;
        const cy = ((c[1]! + c[3]! + c[5]! + c[7]!) / 4) * height;
        const pillW = Math.max(82, item.label.length * 8.2 + 18);
        const pillH = 26;
        const px = Math.max(8, Math.min(width - pillW - 8, cx - pillW / 2));
        const py = Math.max(40, Math.min(height - pillH - 8, cy - pillH / 2));

        const strokeColor = item.status === 0 ? '#9CA3AF' : item.tierColor;
        const textColor = item.tierColor === '#F9FAFB' ? '#111827' : '#FFFFFF';

        return (
          <React.Fragment key={item.trackId}>
            <Path path={p} color={strokeColor} style="stroke" strokeWidth={2.5} />
            <RoundedRect
              x={px}
              y={py}
              width={pillW}
              height={pillH}
              r={13}
              color={item.status === 0 ? 'rgba(17,24,39,0.75)' : item.tierColor}
            />
            {font && (
              <Text
                x={px + 9}
                y={py + 18}
                text={item.label}
                font={font}
                color={item.status === 0 ? '#E5E7EB' : textColor}
              />
            )}
          </React.Fragment>
        );
      })}
    </Canvas>
  );
};
