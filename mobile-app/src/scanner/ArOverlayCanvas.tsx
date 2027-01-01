import React, { memo, useCallback, useMemo } from 'react';
import { Pressable, StyleSheet, Text, View, type GestureResponderEvent } from 'react-native';
import {
  Canvas,
  Picture,
  Skia,
  PaintStyle,
  createPicture
} from '@shopify/react-native-skia';
import { useDerivedValue, type SharedValue } from 'react-native-reanimated';
import type { TrackOverlayItem } from '../types/models';

interface ArOverlayCanvasProps {
  width: number;
  height: number;
  itemsShared: SharedValue<TrackOverlayItem[]>;
  items: TrackOverlayItem[];
  onSelectTrack: (item: TrackOverlayItem) => void;
}

/** Upright camera preview aspect (720x1280 portrait). Adjust if camera format changes. */
const CAMERA_UPRIGHT_ASPECT = 720 / 1280;

function computeCoverTransform(viewW: number, viewH: number) {
  'worklet';
  const viewAspect = viewW / Math.max(1, viewH);
  if (viewAspect < CAMERA_UPRIGHT_ASPECT) {
    // Tall phone screen (e.g. 9:20 Xiaomi vs 9:16 camera) crops left/right
    const drawW = viewH * CAMERA_UPRIGHT_ASPECT;
    return { drawW, drawH: viewH, offX: (viewW - drawW) / 2, offY: 0 };
  }
  const drawH = viewW / CAMERA_UPRIGHT_ASPECT;
  return { drawW: viewW, drawH, offX: 0, offY: (viewH - drawH) / 2 };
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
 * Single-node GPU polygon overlay (Skia `createPicture`) + crisp native `<Text>` pills.
 * Fixes the Skia 2.2 / Reanimated 4 worklet `SkFont` blank-text issue and aligns normalized
 * camera coordinates using the exact `resizeMode="cover"` transform.
 */
const ArOverlayCanvasComponent: React.FC<ArOverlayCanvasProps> = ({
  width,
  height,
  itemsShared,
  items,
  onSelectTrack
}) => {
  const cover = useMemo(() => computeCoverTransform(width, height), [width, height]);

  const picture = useDerivedValue(() => {
    const list = itemsShared.value;
    const { drawW, drawH, offX, offY } = computeCoverTransform(width, height);
    return createPicture((canvas) => {
      if (!list || list.length === 0) return;

      const strokePaint = Skia.Paint();
      strokePaint.setStyle(PaintStyle.Stroke);
      strokePaint.setStrokeWidth(3);
      strokePaint.setAntiAlias(true);

      const path = Skia.Path.Make();

      for (let i = 0; i < list.length; i++) {
        const item = list[i]!;
        const c = item.corners;
        if (!c || c.length < 8) continue;

        const isScanning = item.status === 0;
        const strokeCol = isScanning ? '#22D3EE' : item.tierColor;

        path.reset();
        path.moveTo(c[0]! * drawW + offX, c[1]! * drawH + offY);
        path.lineTo(c[2]! * drawW + offX, c[3]! * drawH + offY);
        path.lineTo(c[4]! * drawW + offX, c[5]! * drawH + offY);
        path.lineTo(c[6]! * drawW + offX, c[7]! * drawH + offY);
        path.close();

        strokePaint.setColor(Skia.Color(strokeCol));
        canvas.drawPath(path, strokePaint);
      }
    }, { width, height });
  }, [itemsShared, width, height]);

  const handleTap = useCallback((e: GestureResponderEvent) => {
    const { locationX, locationY } = e.nativeEvent;
    const list = itemsShared.value;
    const { drawW, drawH, offX, offY } = cover;
    for (let i = list.length - 1; i >= 0; i--) {
      const item = list[i]!;
      const c = item.corners;
      if (!c || c.length < 8) continue;
      const polyPx = c.map((v, idx) =>
        idx % 2 === 0 ? v * drawW + offX : v * drawH + offY
      );
      if (pointInPolygon(locationX, locationY, polyPx)) {
        onSelectTrack(item);
        return;
      }
    }
  }, [itemsShared, cover, onSelectTrack]);

  return (
    <View style={[StyleSheet.absoluteFill, styles.overlayRoot]} pointerEvents="box-none">
      <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
        <Picture picture={picture} />
      </Canvas>
      <Pressable style={StyleSheet.absoluteFill} onPress={handleTap} />

      {/* Crisp native Text pills (guaranteed rendering with card name + USD price + set) */}
      <View style={StyleSheet.absoluteFill} pointerEvents="box-none">
        {items.map((item) => {
          const c = item.corners;
          if (!c || c.length < 8) return null;
          const isScanning = item.status === 0;
          if (isScanning && !item.name) return null;
          const cx = ((c[0]! + c[2]! + c[4]! + c[6]!) / 4) * cover.drawW + cover.offX;
          const cy = ((c[1]! + c[3]! + c[5]! + c[7]!) / 4) * cover.drawH + cover.offY;
          const left = Math.max(8, Math.min(width - 148, cx - 68));
          const top = Math.max(44, Math.min(height - 110, cy - (item.name ? 22 : 13)));
          const isLightBg =
            !isScanning && (item.tierColor === '#F9FAFB' || item.tierColor === '#F59E0B');

          return (
            <Pressable
              key={item.trackId}
              onPress={() => onSelectTrack(item)}
              style={[
                styles.pill,
                {
                  left,
                  top,
                  backgroundColor: isScanning ? 'rgba(15, 23, 42, 0.88)' : item.tierColor,
                  borderColor: isScanning ? 'rgba(34, 211, 238, 0.7)' : 'rgba(0,0,0,0.22)'
                }
              ]}
            >
              {item.name ? (
                <Text
                  numberOfLines={1}
                  style={[styles.pillName, { color: isLightBg ? '#1F2937' : '#E2E8F0' }]}
                >
                  {item.name}
                </Text>
              ) : null}
              <Text
                numberOfLines={1}
                style={[styles.pillPrice, { color: isLightBg ? '#111827' : '#FFFFFF' }]}
              >
                {item.label}
              </Text>
            </Pressable>
          );
        })}
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  overlayRoot: { zIndex: 1 },
  pill: {
    position: 'absolute',
    maxWidth: 156,
    minWidth: 66,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 12,
    borderWidth: 1,
    alignItems: 'center'
  },
  pillName: {
    fontSize: 10,
    fontWeight: '600',
    lineHeight: 12
  },
  pillPrice: {
    fontSize: 12,
    fontWeight: '800',
    lineHeight: 15,
    fontVariant: ['tabular-nums']
  }
});

export const ArOverlayCanvas = memo(ArOverlayCanvasComponent);
