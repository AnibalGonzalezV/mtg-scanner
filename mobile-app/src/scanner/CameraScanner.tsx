import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
  useFrameProcessor
} from 'react-native-vision-camera';
import { Worklets } from 'react-native-worklets-core';
import { priceDb } from '../db/PriceDatabase';
import {
  formatCentsUsd,
  getEffectivePriceCents,
  getPriceTierColor,
  type FrameScanResult,
  type TrackOverlayItem
} from '../types/models';
import { ArOverlayCanvas } from './ArOverlayCanvas';
import { fetchNativeTelemetry, resetNativeTracker, scanFrameNative } from './MtgVisionBridge';
import { TelemetryHud, type HudStats } from './TelemetryHud';

interface CameraScannerProps {
  sqliteCards: number;
  sqliteBatchMs: number;
  bootStatus: string;
}

export const CameraScanner: React.FC<CameraScannerProps> = ({
  sqliteCards,
  sqliteBatchMs,
  bootStatus
}) => {
  const { width, height } = useWindowDimensions();
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const format = useCameraFormat(device, [
    { videoResolution: { width: 1280, height: 720 } },
    { fps: 60 }
  ]);

  const [frozen, setFrozen] = useState(false);
  const [overlayItems, setOverlayItems] = useState<TrackOverlayItem[]>([]);
  const [totalCents, setTotalCents] = useState(0);
  const [hud, setHud] = useState<HudStats>({
    uiFps: 0,
    l1Fps: 0,
    lane1Ms: 0,
    lane2Ms: 0,
    ramRssMb: 0,
    queueDepth: 0,
    detectorLoaded: false,
    embedderLoaded: false,
    indexVectors: 0,
    sqliteCards,
    sqliteBatchMs,
    activeTracks: 0
  });

  const uiTimestamps = useRef<number[]>([]);
  const l1Timestamps = useRef<number[]>([]);
  const latestMetrics = useRef({ lane1Ms: 0, lane2Ms: 0, ramRssMb: 0, queueDepth: 0 });

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  // Measure UI / Skia render FPS independently via requestAnimationFrame
  useEffect(() => {
    let rafId = 0;
    const tick = () => {
      uiTimestamps.current.push(Date.now());
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // Periodically pull native engine health + separated UI FPS vs L1 FPS
  useEffect(() => {
    const id = setInterval(async () => {
      const t = await fetchNativeTelemetry();
      const now = Date.now();
      uiTimestamps.current = uiTimestamps.current.filter((ts) => now - ts <= 1000);
      l1Timestamps.current = l1Timestamps.current.filter((ts) => now - ts <= 1000);
      setHud((prev) => ({
        ...prev,
        uiFps: uiTimestamps.current.length,
        l1Fps: l1Timestamps.current.length,
        lane1Ms: t?.lane1Ms ?? latestMetrics.current.lane1Ms,
        lane2Ms: t?.lane2Ms ?? latestMetrics.current.lane2Ms,
        ramRssMb: t?.ramRssMb ?? latestMetrics.current.ramRssMb,
        queueDepth: t?.queueDepth ?? latestMetrics.current.queueDepth,
        detectorLoaded: t?.detectorLoaded ?? false,
        embedderLoaded: t?.embedderLoaded ?? false,
        indexVectors: t?.indexVectors ?? 0,
        sqliteCards,
        sqliteBatchMs
      }));
    }, 500);
    return () => clearInterval(id);
  }, [sqliteCards, sqliteBatchMs]);

  const handleFrameResult = useCallback(async (res: FrameScanResult) => {
    latestMetrics.current = {
      lane1Ms: res.lane1Ms,
      lane2Ms: res.lane2Ms,
      ramRssMb: res.ramRssMb,
      queueDepth: res.queueDepth
    };
    if (res.skipped) return;
    l1Timestamps.current.push(Date.now());

    const idsToFetch = Array.from(
      new Set(res.tracks.filter((t) => t.cardId > 0).map((t) => t.cardId))
    );
    const rows = idsToFetch.length > 0 ? await priceDb.getCardsBatch(idsToFetch) : [];
    const byId = new Map(rows.map((r) => [r.id, r]));

    let pageTotal = 0;
    const items: TrackOverlayItem[] = res.tracks.map((t) => {
      const rec = t.cardId > 0 ? byId.get(t.cardId) : undefined;
      if (!rec) {
        return {
          trackId: t.trackId,
          cardId: t.cardId,
          status: t.status,
          corners: t.corners,
          label: t.status === 0 ? '...' : '?',
          tierColor: '#6B7280',
          priceCents: null
        };
      }
      const priceCents = getEffectivePriceCents(rec);
      if (priceCents !== null) pageTotal += priceCents;
      const star = rec.defaultFinish === 'foil' ? ' ★' : '';
      return {
        trackId: t.trackId,
        cardId: t.cardId,
        status: t.status,
        corners: t.corners,
        label: `${formatCentsUsd(priceCents)}${star} · ${rec.setCode}`,
        tierColor: getPriceTierColor(priceCents),
        priceCents
      };
    });

    setOverlayItems(items);
    setTotalCents(pageTotal);
    setHud((prev) => ({ ...prev, activeTracks: items.length }));
  }, []);

  const onFrameResultJS = useRef(Worklets.createRunOnJS(handleFrameResult)).current;

  const frameProcessor = useFrameProcessor(
    (frame) => {
      'worklet';
      const result = scanFrameNative(frame);
      if (result != null) {
        onFrameResultJS(result);
      }
    },
    [onFrameResultJS]
  );

  const toggleFreeze = () => {
    setFrozen((prev) => {
      if (prev) {
        resetNativeTracker();
      }
      return !prev;
    });
  };

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.msg}>Se requiere permiso de cámara para escanear cartas.</Text>
        <Pressable style={styles.btn} onPress={requestPermission}>
          <Text style={styles.btnText}>Conceder permiso</Text>
        </Pressable>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.center}>
        <Text style={styles.msg}>No se encontró cámara trasera.</Text>
      </View>
    );
  }

  return (
    <View style={styles.root}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        format={format}
        isActive={!frozen}
        pixelFormat="yuv"
        frameProcessor={frozen ? undefined : frameProcessor}
      />

      <ArOverlayCanvas width={width} height={height} items={overlayItems} />
      <TelemetryHud stats={hud} />

      <View style={styles.bottomBar}>
        <View>
          <Text style={styles.totalLabel}>Total detectado ({overlayItems.length})</Text>
          <Text style={styles.totalValue}>{formatCentsUsd(totalCents)} USD</Text>
          <Text style={styles.statusSub}>{bootStatus}</Text>
        </View>
        <Pressable style={[styles.freezeBtn, frozen && styles.freezeBtnActive]} onPress={toggleFreeze}>
          <Text style={styles.btnText}>{frozen ? 'Reanudar' : 'Congelar'}</Text>
        </Pressable>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' },
  center: { flex: 1, backgroundColor: '#0B1018', alignItems: 'center', justifyContent: 'center', padding: 24 },
  msg: { color: '#E2E8F0', fontSize: 16, textAlign: 'center', marginBottom: 16 },
  btn: { backgroundColor: '#2563EB', paddingHorizontal: 20, paddingVertical: 12, borderRadius: 10 },
  btnText: { color: '#FFFFFF', fontWeight: '700', fontSize: 14 },
  bottomBar: {
    position: 'absolute',
    left: 14,
    right: 14,
    bottom: 28,
    backgroundColor: 'rgba(10, 14, 22, 0.86)',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.14)',
    paddingHorizontal: 16,
    paddingVertical: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between'
  },
  totalLabel: { color: '#94A3B8', fontSize: 11, fontWeight: '600' },
  totalValue: { color: '#F8FAFC', fontSize: 22, fontWeight: '800', fontVariant: ['tabular-nums'] },
  statusSub: { color: '#64748B', fontSize: 10, marginTop: 2 },
  freezeBtn: { backgroundColor: '#3B82F6', paddingHorizontal: 18, paddingVertical: 11, borderRadius: 10 },
  freezeBtnActive: { backgroundColor: '#D97706' }
});
