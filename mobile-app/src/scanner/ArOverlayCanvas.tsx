import React, { memo, useCallback, useMemo } from 'react';
import { Pressable, StyleSheet, View, type GestureResponderEvent } from 'react-native';
import {
  Canvas,
  Picture,
  Skia,
  PaintStyle,
  createPicture,
  matchFont
} from '@shopify/react-native-skia';
import { useDerivedValue, type SharedValue } from 'react-native-reanimated';
import type { TrackOverlayItem } from '../types/models';

interface ArOverlayCanvasProps {
  width: number;
  height: number;
  itemsShared: SharedValue<TrackOverlayItem[]>;
  onSelectTrack: (item: TrackOverlayItem) => void;
}

function pointInPolygon(px: number, py: number, pts: number[]): boolean {
  let inside = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const xi = pts[i * 2]!;
    const yi = pts[i * 2 + 1]!;
    const xj = pts[j * 2]!;
    const yj = pts[j * 2 + 1]!;
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-6) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Single-node GPU AR overlay using Skia `createPicture` + 1 derived value.
 * Eliminates the 112 reactive `useDerivedValue` nodes that spiked UI thread & RSS.
 */
const ArOverlayCanvasComponent: React.FC<ArOverlayCanvasProps> = ({
  width,
  height,
  itemsShared,
  onSelectTrack
}) => {
  const font = useMemo(() => matchFont({ fontSize: 13, fontWeight: '700' }), []);

  const picture = useDerivedValue(() => {
    const items = itemsShared.value;
    return createPicture((canvas) => {
      if (!items || items.length === 0) return;

      const strokePaint = Skia.Paint();
      strokePaint.setStyle(PaintStyle.Stroke);
      strokePaint.setStrokeWidth(2.5);
      strokePaint.setAntiAlias(true);

      const fillPaint = Skia.Paint();
      fillPaint.setStyle(PaintStyle.Fill);
      fillPaint.setAntiAlias(true);

      const textPaint = Skia.Paint();
      textPaint.setAntiAlias(true);

      const path = Skia.Path.Make();

      for (let i = 0; i < items.length; i++) {
        const item = items[i]!;
        const c = item.corners;
        if (!c || c.length < 8) continue;

        const isScanning = item.status === 0;
        const strokeCol = isScanning ? '#9CA3AF' : item.tierColor;

        path.reset();
        path.moveTo(c[0]! * width, c[1]! * height);
        path.lineTo(c[2]! * width, c[3]! * height);
        path.lineTo(c[4]! * width, c[5]! * height);
        path.lineTo(c[6]! * width, c[7]! * height);
        path.close();

        strokePaint.setColor(Skia.Color(strokeCol));
        canvas.drawPath(path, strokePaint);

        const cx = ((c[0]! + c[2]! + c[4]! + c[6]!) / 4) * width;
        const cy = ((c[1]! + c[3]! + c[5]! + c[7]!) / 4) * height;
        const pillW = Math.max(82, item.label.length * 8.2 + 18);
        const pillH = 26;
        const px = Math.max(8, Math.min(width - pillW - 8, cx - pillW / 2));
        const py = Math.max(40, Math.min(height - pillH - 8, cy - pillH / 2));

        fillPaint.setColor(Skia.Color(isScanning ? 'rgba(17,24,39,0.78)' : item.tierColor));
        canvas.drawRRect(Skia.RRectXY(Skia.XYWHRect(px, py, pillW, pillH), 13, 13), fillPaint);

        if (font) {
          const textCol = isScanning
            ? '#E5E7EB'
            : item.tierColor === '#F9FAFB'
              ? '#111827'
              : '#FFFFFF';
          textPaint.setColor(Skia.Color(textCol));
          canvas.drawText(item.label, px + 9, py + 18, textPaint, font);
        }
      }
    });
  }, [itemsShared, width, height, font]);

  const handleTap = useCallback((e: GestureResponderEvent) => {
    const { locationX, locationY } = e.nativeEvent;
    const list = itemsShared.value;
    for (let i = list.length - 1; i >= 0; i--) {
      const item = list[i]!;
      const c = item.corners;
      if (!c || c.length < 8) continue;
      const cx = ((c[0]! + c[2]! + c[4]! + c[6]!) / 4) * width;
      const cy = ((c[1]! + c[3]! + c[5]! + c[7]!) / 4) * height;
      const pillW = Math.max(82, item.label.length * 8.2 + 18);
      const px = Math.max(8, Math.min(width - pillW - 8, cx - pillW / 2));
      const py = Math.max(40, Math.min(height - 34, cy - 13));
      if (locationX >= px - 8 && locationX <= px + pillW + 8 && locationY >= py - 8 && locationY <= py + 34) {
        onSelectTrack(item);
        return;
      }
    }
    for (let i = list.length - 1; i >= 0; i--) {
      const item = list[i]!;
      if (!item.corners || item.corners.length < 8) continue;
      const polyPx = item.corners.map((v, idx) => v * (idx % 2 === 0 ? width : height));
      if (pointInPolygon(locationX, locationY, polyPx)) {
        onSelectTrack(item);
        return;
      }
    }
  }, [itemsShared, width, height, onSelectTrack]);

  return (
    <View style={[StyleSheet.absoluteFill, styles.overlayRoot]} pointerEvents="box-none">
      <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
        <Picture picture={picture} />
      </Canvas>
      <Pressable style={StyleSheet.absoluteFill} onPress={handleTap} />
    </View>
  );
};

const styles = StyleSheet.create({
  overlayRoot: { zIndex: 1 }
});

export const ArOverlayCanvas = memo(ArOverlayCanvasComponent);
