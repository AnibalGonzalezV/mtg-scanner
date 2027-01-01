import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Image, Pressable, StyleSheet, Switch, Text, useWindowDimensions, View } from 'react-native';
import BottomSheet from '@gorhom/bottom-sheet';
import * as FileSystem from 'expo-file-system/legacy';
import { useSharedValue } from 'react-native-reanimated';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
  useFrameProcessor
} from 'react-native-vision-camera';
import { Worklets } from 'react-native-worklets-core';
import { LegalModal } from '../components/LegalModal';
import { priceDb } from '../db/PriceDatabase';
import {
  formatCentsUsd,
  getEffectivePriceCents,
  getPriceTierColor,
  type CardPriceRecord,
  type CardSlotOverride,
  type FinishChoice,
  type FrameScanResult,
  type TrackOverlayItem
} from '../types/models';
import { ArOverlayCanvas } from './ArOverlayCanvas';
import { CardInspectorSheet } from './CardInspectorSheet';
import {
  fetchNativeTelemetry,
  resetNativeTracker,
  scanFrameNative,
  setNativeOcrEnabled
} from './MtgVisionBridge';
import { TelemetryHud, type HudStats } from './TelemetryHud';

interface CameraScannerProps {
  sqliteCards: number;
  sqliteBatchMs: number;
  bootStatus: string;
  updateStatus: string | null;
}

export const CameraScanner: React.FC<CameraScannerProps> = ({
  sqliteCards,
  sqliteBatchMs,
  bootStatus,
  updateStatus
}) => {
  const { width, height } = useWindowDimensions();
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const format = useCameraFormat(device, [
    { videoResolution: { width: 1280, height: 720 } },
    { fps: 60 }
  ]);

  const cameraRef = useRef<Camera | null>(null);
  const sheetRef = useRef<BottomSheet | null>(null);
  const overlayShared = useSharedValue<TrackOverlayItem[]>([]);
  const overridesRef = useRef<Map<number, CardSlotOverride>>(new Map());
  const latestRecordsRef = useRef<Map<number, CardPriceRecord>>(new Map());
  const frozenRef = useRef(false);
  const freezingRef = useRef(false);
  const frozenUriRef = useRef<string | null>(null);

  const [frozen, setFrozen] = useState(false);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [ocrEnabled, setOcrEnabled] = useState(false);
  const [legalVisible, setLegalVisible] = useState(false);
  const [totalCents, setTotalCents] = useState(0);
  const [detectedCount, setDetectedCount] = useState(0);
  const [overlayItems, setOverlayItems] = useState<TrackOverlayItem[]>([]);
  const [inspectedTrackId, setInspectedTrackId] = useState<number | null>(null);
  const [inspectedCard, setInspectedCard] = useState<CardPriceRecord | null>(null);
  const [inspectedFinish, setInspectedFinish] = useState<FinishChoice>('normal');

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
  const latestMetrics = useRef({ lane1Ms: 0, lane2Ms: 0, ramRssMb: 0, queueDepth: 0, tracks: 0 });
  const lastSummaryUpdateRef = useRef(0);
  const lastTotalRef = useRef(-1);
  const lastCountRef = useRef(-1);

  useEffect(() => {
    latestRecordsRef.current.clear();
  }, [sqliteCards]);

  useEffect(() => {
    frozenRef.current = frozen;
  }, [frozen]);

  useEffect(() => {
    frozenUriRef.current = frozenUri;
  }, [frozenUri]);

  useEffect(() => {
    return () => {
      if (frozenUriRef.current) {
        FileSystem.deleteAsync(frozenUriRef.current, { idempotent: true }).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  useEffect(() => {
    setNativeOcrEnabled(ocrEnabled);
  }, [ocrEnabled]);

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

  // Throttle HUD text updates strictly to ~2 Hz (500 ms) so React never fights Skia/Camera
  useEffect(() => {
    const id = setInterval(async () => {
      const t = await fetchNativeTelemetry();
      const now = Date.now();
      uiTimestamps.current = uiTimestamps.current.filter((ts) => now - ts <= 1000);
      l1Timestamps.current = l1Timestamps.current.filter((ts) => now - ts <= 1000);
      setHud({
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
        sqliteBatchMs,
        activeTracks: latestMetrics.current.tracks
      });
    }, 500);
    return () => clearInterval(id);
  }, [sqliteCards, sqliteBatchMs]);

  const recomputeTotalsAndOverlay = useCallback((baseItems: TrackOverlayItem[]) => {
    let pageTotal = 0;
    const updated = baseItems.map((item) => {
      const ov = overridesRef.current.get(item.trackId);
      const rec = ov
        ? latestRecordsRef.current.get(ov.cardId)
        : item.cardId > 0
          ? latestRecordsRef.current.get(item.cardId)
          : undefined;
      if (!rec) return item;
      const finish = ov?.finish ?? rec.defaultFinish;
      const priceCents = getEffectivePriceCents(rec, finish);
      if (priceCents !== null) pageTotal += priceCents;
      const star = finish === 'foil' ? ' ★' : finish === 'etched' ? ' ◆' : '';
      const reprintMark = rec.sameArtCount > 1 ? ' ⇄' : '';
      return {
        ...item,
        cardId: rec.id,
        selectedFinish: finish,
        priceCents,
        hasSameArtReprints: rec.sameArtCount > 1,
        label: `${formatCentsUsd(priceCents)}${star} · ${rec.setCode}${reprintMark}`,
        name: rec.name,
        tierColor: getPriceTierColor(priceCents)
      };
    });
    overlayShared.value = updated;
    setOverlayItems(updated);
    setTotalCents(pageTotal);
    setDetectedCount(updated.length);
  }, [overlayShared]);

  const handleFrameResult = useCallback(async (res: FrameScanResult) => {
    if (frozenRef.current) return;
    latestMetrics.current = {
      lane1Ms: res.lane1Ms,
      lane2Ms: res.lane2Ms,
      ramRssMb: res.ramRssMb,
      queueDepth: res.queueDepth,
      tracks: res.tracks.length
    };
    if (res.skipped) return;
    l1Timestamps.current.push(Date.now());

    const missingIds = Array.from(
      new Set(
        res.tracks
          .map((t) => overridesRef.current.get(t.trackId)?.cardId ?? t.cardId)
          .filter((id) => id > 0 && !latestRecordsRef.current.has(id))
      )
    );
    if (missingIds.length > 0) {
      const rows = await priceDb.getCardsBatch(missingIds);
      for (const r of rows) latestRecordsRef.current.set(r.id, r);
    }

    let pageTotal = 0;
    const items: TrackOverlayItem[] = res.tracks.map((t) => {
      const ov = overridesRef.current.get(t.trackId);
      const effId = ov?.cardId ?? t.cardId;
      const rec = effId > 0 ? latestRecordsRef.current.get(effId) : undefined;
      if (!rec) {
        return {
          trackId: t.trackId,
          cardId: t.cardId,
          status: t.status,
          corners: t.corners,
          label: t.status === 0 ? 'Carta' : '?',
          tierColor: '#6B7280',
          priceCents: null,
          hasSameArtReprints: false,
          selectedFinish: 'normal'
        };
      }
      const finish = ov?.finish ?? rec.defaultFinish;
      const priceCents = getEffectivePriceCents(rec, finish);
      if (priceCents !== null) pageTotal += priceCents;
      const star = finish === 'foil' ? ' ★' : finish === 'etched' ? ' ◆' : '';
      const reprintMark = rec.sameArtCount > 1 ? ' ⇄' : '';
      return {
        trackId: t.trackId,
        cardId: rec.id,
        status: t.status,
        corners: t.corners,
        label: `${formatCentsUsd(priceCents)}${star} · ${rec.setCode}${reprintMark}`,
        name: rec.name,
        tierColor: getPriceTierColor(priceCents),
        priceCents,
        hasSameArtReprints: rec.sameArtCount > 1,
        selectedFinish: finish
      };
    });

    // Write directly to Reanimated SharedValue for GPU polygons + update native Text pills
    overlayShared.value = items;
    setOverlayItems(items);

    const now = Date.now();
    if (now - lastSummaryUpdateRef.current >= 250) {
      lastSummaryUpdateRef.current = now;
      if (pageTotal !== lastTotalRef.current) {
        lastTotalRef.current = pageTotal;
        setTotalCents(pageTotal);
      }
      if (items.length !== lastCountRef.current) {
        lastCountRef.current = items.length;
        setDetectedCount(items.length);
      }
    }
  }, [overlayShared]);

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

  const handleSelectTrack = useCallback(async (item: TrackOverlayItem) => {
    let rec: CardPriceRecord | null = null;
    if (item.cardId > 0) {
      rec = await priceDb.getCardById(item.cardId);
    } else if (__DEV__) {
      rec = await priceDb.findSampleReprintCard();
    }
    if (!rec) return;
    latestRecordsRef.current.set(rec.id, rec);
    const ov = overridesRef.current.get(item.trackId);
    setInspectedTrackId(item.trackId);
    setInspectedCard(rec);
    setInspectedFinish(ov?.finish ?? rec.defaultFinish);
    sheetRef.current?.snapToIndex(0);
  }, []);

  const handleOpenDemoInspector = useCallback(async () => {
    const rec = await priceDb.findSampleReprintCard();
    if (!rec) return;
    latestRecordsRef.current.set(rec.id, rec);
    setInspectedTrackId(-1);
    setInspectedCard(rec);
    setInspectedFinish(rec.defaultFinish);
    sheetRef.current?.snapToIndex(0);
  }, []);

  const handleChangeFinish = useCallback((finish: FinishChoice) => {
    if (inspectedTrackId === null || !inspectedCard) return;
    overridesRef.current.set(inspectedTrackId, { cardId: inspectedCard.id, finish });
    setInspectedFinish(finish);
    recomputeTotalsAndOverlay(overlayShared.value);
  }, [inspectedTrackId, inspectedCard, overlayShared, recomputeTotalsAndOverlay]);

  const handleSelectReprint = useCallback((reprint: CardPriceRecord) => {
    if (inspectedTrackId === null) return;
    latestRecordsRef.current.set(reprint.id, reprint);
    overridesRef.current.set(inspectedTrackId, { cardId: reprint.id, finish: reprint.defaultFinish });
    setInspectedCard(reprint);
    setInspectedFinish(reprint.defaultFinish);
    recomputeTotalsAndOverlay(overlayShared.value);
  }, [inspectedTrackId, overlayShared, recomputeTotalsAndOverlay]);

  const handleCloseSheet = useCallback(() => {
    setInspectedTrackId(null);
    setInspectedCard(null);
  }, []);

  const handleToggleOcr = useCallback((next: boolean) => {
    setOcrEnabled(next);
  }, []);

  const handleOpenLegal = useCallback(() => {
    setLegalVisible(true);
  }, []);

  const handleCloseLegal = useCallback(() => {
    setLegalVisible(false);
  }, []);

  const toggleFreeze = useCallback(async () => {
    if (freezingRef.current) return;
    if (!frozenRef.current) {
      freezingRef.current = true;
      let snapUri: string | null = null;
      try {
        const snap = await cameraRef.current?.takeSnapshot({ quality: 85 });
        if (snap?.path) {
          snapUri = snap.path.startsWith('file://') ? snap.path : `file://${snap.path}`;
        }
      } catch (err) {
        console.warn('Snapshot failed:', (err as Error).message);
      }
      frozenRef.current = true;
      setFrozenUri(snapUri);
      setFrozen(true);
      freezingRef.current = false;
    } else {
      const prevUri = frozenUriRef.current;
      frozenRef.current = false;
      setFrozen(false);
      setFrozenUri(null);
      overridesRef.current.clear();
      resetNativeTracker();
      if (prevUri) {
        FileSystem.deleteAsync(prevUri, { idempotent: true }).catch(() => {});
      }
    }
  }, []);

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
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        format={format}
        isActive={!frozen}
        pixelFormat="yuv"
        frameProcessor={frozen ? undefined : frameProcessor}
      />

      {frozen && frozenUri ? (
        <View style={StyleSheet.absoluteFill} pointerEvents="none">
          <Image
            source={{ uri: frozenUri }}
            style={StyleSheet.absoluteFill}
            resizeMode="cover"
          />
        </View>
      ) : null}

      <ArOverlayCanvas
        width={width}
        height={height}
        itemsShared={overlayShared}
        items={overlayItems}
        onSelectTrack={handleSelectTrack}
      />

      <TelemetryHud stats={hud} />

      {/* Top-right compact controls: OCR switch + About/Licenses */}
      <View style={styles.topRight} pointerEvents="box-none">
        <View style={styles.ocrPill}>
          <Text style={styles.ocrLabel}>OCR</Text>
          <Switch
            value={ocrEnabled}
            onValueChange={handleToggleOcr}
            thumbColor={ocrEnabled ? '#2DD4BF' : '#94A3B8'}
            trackColor={{ false: '#334155', true: '#115E59' }}
          />
        </View>
        <Pressable style={styles.infoBtn} hitSlop={8} onPress={handleOpenLegal}>
          <Text style={styles.infoText}>Acerca de</Text>
        </Pressable>
        {__DEV__ && (
          <Pressable style={styles.demoBtn} hitSlop={8} onPress={handleOpenDemoInspector}>
            <Text style={styles.demoText}>Demo</Text>
          </Pressable>
        )}
      </View>

      <View style={styles.bottomBar} pointerEvents="box-none">
        <View style={styles.totalBlock} pointerEvents="none">
          <Text style={styles.totalLabel}>Total detectado ({detectedCount})</Text>
          <Text style={styles.totalValue}>{formatCentsUsd(totalCents)} USD</Text>
          <Text style={styles.statusSub}>{updateStatus ?? bootStatus}</Text>
        </View>
        <Pressable
          style={[styles.freezeBtn, frozen && styles.freezeBtnActive]}
          hitSlop={8}
          onPress={toggleFreeze}
        >
          <Text style={styles.btnText}>{frozen ? 'Reanudar' : 'Congelar'}</Text>
        </Pressable>
      </View>

      <CardInspectorSheet
        sheetRef={sheetRef}
        trackId={inspectedTrackId}
        card={inspectedCard}
        selectedFinish={inspectedFinish}
        ocrEnabled={ocrEnabled}
        onChangeFinish={handleChangeFinish}
        onSelectReprint={handleSelectReprint}
        onClose={handleCloseSheet}
      />

      <LegalModal visible={legalVisible} onClose={handleCloseLegal} />
    </View>
  );
};

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' },
  center: { flex: 1, backgroundColor: '#0B1018', alignItems: 'center', justifyContent: 'center', padding: 24 },
  msg: { color: '#E2E8F0', fontSize: 16, textAlign: 'center', marginBottom: 16 },
  btn: { backgroundColor: '#2563EB', paddingHorizontal: 20, paddingVertical: 12, borderRadius: 10 },
  btnText: { color: '#FFFFFF', fontWeight: '700', fontSize: 14 },
  topRight: { position: 'absolute', top: 44, right: 12, alignItems: 'flex-end', gap: 6, zIndex: 25, elevation: 25 },
  ocrPill: { flexDirection: 'row', alignItems: 'center', backgroundColor: 'rgba(10,14,22,0.80)', borderRadius: 20, paddingLeft: 10, paddingRight: 4, paddingVertical: 2, borderWidth: 1, borderColor: 'rgba(255,255,255,0.16)' },
  ocrLabel: { color: '#E2E8F0', fontSize: 10, fontWeight: '700', marginRight: 4 },
  infoBtn: { backgroundColor: 'rgba(10,14,22,0.80)', borderRadius: 14, paddingHorizontal: 10, paddingVertical: 5, borderWidth: 1, borderColor: 'rgba(255,255,255,0.16)' },
  infoText: { color: '#CBD5E1', fontSize: 10, fontWeight: '600' },
  demoBtn: { backgroundColor: 'rgba(30,58,138,0.88)', borderRadius: 14, paddingHorizontal: 10, paddingVertical: 5, borderWidth: 1, borderColor: 'rgba(147,197,253,0.45)' },
  demoText: { color: '#DBEAFE', fontSize: 10, fontWeight: '700' },
  bottomBar: {
    position: 'absolute',
    left: 14,
    right: 14,
    bottom: 28,
    zIndex: 25,
    elevation: 25,
    backgroundColor: 'rgba(10, 14, 22, 0.88)',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.14)',
    paddingHorizontal: 16,
    paddingVertical: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between'
  },
  totalBlock: { flex: 1, paddingRight: 10 },
  totalLabel: { color: '#94A3B8', fontSize: 11, fontWeight: '600' },
  totalValue: { color: '#F8FAFC', fontSize: 22, fontWeight: '800', fontVariant: ['tabular-nums'] },
  statusSub: { color: '#64748B', fontSize: 10, marginTop: 2 },
  freezeBtn: { backgroundColor: '#3B82F6', paddingHorizontal: 18, paddingVertical: 11, borderRadius: 10 },
  freezeBtnActive: { backgroundColor: '#D97706' }
});
