import React, { memo, useCallback, useEffect, useMemo, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import BottomSheet, {
  BottomSheetBackdrop,
  BottomSheetScrollView,
  type BottomSheetBackdropProps
} from '@gorhom/bottom-sheet';
import { priceDb } from '../db/PriceDatabase';
import {
  formatCentsUsd,
  getFinishBuylistCents,
  getFinishPriceCents,
  type CardPriceRecord,
  type FinishChoice
} from '../types/models';
import { recognizeCornerOcrNative } from './MtgVisionBridge';

interface CardInspectorSheetProps {
  sheetRef: React.RefObject<BottomSheet | null>;
  trackId: number | null;
  card: CardPriceRecord | null;
  selectedFinish: FinishChoice;
  ocrEnabled: boolean;
  onChangeFinish: (finish: FinishChoice) => void;
  onSelectReprint: (reprint: CardPriceRecord) => void;
  onClose: () => void;
}

const FINISH_LABELS: Record<FinishChoice, string> = {
  normal: 'Normal',
  foil: 'Foil',
  etched: 'Etched'
};

const CardInspectorSheetComponent: React.FC<CardInspectorSheetProps> = ({
  sheetRef,
  trackId,
  card,
  selectedFinish,
  ocrEnabled,
  onChangeFinish,
  onSelectReprint,
  onClose
}) => {
  const snapPoints = useMemo(() => ['55%', '90%'], []);
  const [reprints, setReprints] = useState<CardPriceRecord[]>([]);
  const [ocrStatus, setOcrStatus] = useState<string | null>(null);

  const renderBackdrop = useCallback(
    (props: BottomSheetBackdropProps) => (
      <BottomSheetBackdrop
        {...props}
        disappearsOnIndex={-1}
        appearsOnIndex={0}
        opacity={0.45}
      />
    ),
    []
  );

  useEffect(() => {
    let active = true;
    setOcrStatus(null);
    if (!card) {
      setReprints([]);
      return;
    }
    if (card.sameArtCount > 1) {
      priceDb.getSameArtReprints(card.artGroupId).then((rows) => {
        if (active) setReprints(rows);
      });
    } else {
      setReprints([]);
    }
    return () => {
      active = false;
    };
  }, [card?.id, card?.artGroupId, card?.sameArtCount]);

  const handleRunOcr = async () => {
    if (!trackId || trackId <= 0 || !card) {
      setOcrStatus('OCR requiere un track de cámara activo.');
      return;
    }
    setOcrStatus('Leyendo esquina inferior izquierda (ML Kit)...');
    try {
      const res = await recognizeCornerOcrNative(trackId);
      if (!res || (!res.setCode && !res.collectorNumber)) {
        setOcrStatus('No se detectó texto legible en la esquina.');
        return;
      }
      if (res.setCode && res.collectorNumber) {
        const match = await priceDb.findBySetCollector(res.setCode, res.collectorNumber);
        if (match) {
          onSelectReprint(match);
          setOcrStatus(`OCR coincidencia: ${match.setCode} #${match.collectorNumber}`);
          return;
        }
      }
      setOcrStatus(`OCR leído: "${res.setCode} ${res.collectorNumber}" (sin match exacto)`);
    } catch (err) {
      setOcrStatus(`Error OCR: ${(err as Error).message}`);
    }
  };

  const retailCents = card ? getFinishPriceCents(card, selectedFinish) : null;
  const buylistCents = card ? getFinishBuylistCents(card, selectedFinish) : null;

  return (
    <BottomSheet
      ref={sheetRef}
      index={-1}
      snapPoints={snapPoints}
      enableDynamicSizing={false}
      enablePanDownToClose
      onClose={onClose}
      containerStyle={styles.sheetContainer}
      backgroundStyle={styles.sheetBg}
      handleIndicatorStyle={styles.handle}
      backdropComponent={card ? renderBackdrop : undefined}
    >
      <BottomSheetScrollView
        style={styles.scroll}
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator
        keyboardShouldPersistTaps="handled"
      >
        {card ? (
          <>
            <View style={styles.headerRow}>
              <View style={styles.titleBlock}>
                <Text style={styles.cardName}>{card.name}</Text>
                <Text style={styles.setLine}>
                  {card.setCode} · {card.setName} #{card.collectorNumber}
                </Text>
                <View style={styles.tagRow}>
                  {card.isBorderless && <Text style={styles.tag}>Borderless</Text>}
                  {card.isRetro && <Text style={styles.tag}>Retro</Text>}
                  {card.isShowcase && <Text style={styles.tag}>Showcase</Text>}
                </View>
              </View>
              <Text style={styles.retailBig}>{formatCentsUsd(retailCents)}</Text>
            </View>

            {/* Toggle Normal / Foil / Etched */}
            <View style={styles.finishRow}>
              {(['normal', 'foil', 'etched'] as FinishChoice[]).map((finish) => {
                const avail = getFinishPriceCents(card, finish) !== null;
                const active = selectedFinish === finish;
                return (
                  <Pressable
                    key={finish}
                    disabled={!avail}
                    onPress={() => onChangeFinish(finish)}
                    style={[
                      styles.finishBtn,
                      active && styles.finishBtnActive,
                      !avail && styles.finishBtnDisabled
                    ]}
                  >
                    <Text style={[styles.finishText, active && styles.finishTextActive, !avail && styles.finishTextDisabled]}>
                      {FINISH_LABELS[finish]}
                    </Text>
                    <Text style={[styles.finishPrice, !avail && styles.finishTextDisabled]}>
                      {avail ? formatCentsUsd(getFinishPriceCents(card, finish)) : 'N/A'}
                    </Text>
                  </Pressable>
                );
              })}
            </View>

            {/* Buylist Card Kingdom */}
            <View style={styles.buylistBox}>
              <Text style={styles.buylistLabel}>Card Kingdom Buylist ({FINISH_LABELS[selectedFinish]})</Text>
              <Text style={buylistCents !== null ? styles.buylistValue : styles.buylistInactive}>
                {buylistCents !== null ? formatCentsUsd(buylistCents) : 'Sin compra activa'}
              </Text>
            </View>

            {/* Optional on-demand ML Kit OCR disambiguation */}
            {ocrEnabled && card.sameArtCount > 1 && (
              <View style={styles.ocrBox}>
                <Pressable style={styles.ocrBtn} onPress={handleRunOcr}>
                  <Text style={styles.ocrBtnText}>Desempatar edición con OCR (ML Kit)</Text>
                </Pressable>
                {ocrStatus && <Text style={styles.ocrStatus}>{ocrStatus}</Text>}
              </View>
            )}

            {/* Quick Reprint Selector grouped by art_group_id */}
            {reprints.length > 1 && (
              <View style={styles.reprintsSection}>
                <Text style={styles.sectionTitle}>¿Otra edición? (mismo arte · {reprints.length})</Text>
                {reprints.map((rep) => {
                  const isCurrent = rep.id === card.id;
                  const repPrice = getFinishPriceCents(rep, rep.defaultFinish) ?? rep.priceNormalCents ?? rep.priceFoilCents;
                  return (
                    <Pressable
                      key={rep.id}
                      onPress={() => onSelectReprint(rep)}
                      style={[styles.reprintRow, isCurrent && styles.reprintRowActive]}
                    >
                      <View style={styles.reprintInfo}>
                        <Text style={styles.reprintSet}>
                          {rep.setCode} #{rep.collectorNumber} · {rep.setName}
                        </Text>
                        <View style={styles.tagRow}>
                          {rep.isBorderless && <Text style={styles.tagSmall}>Borderless</Text>}
                          {rep.isRetro && <Text style={styles.tagSmall}>Retro</Text>}
                          {rep.isShowcase && <Text style={styles.tagSmall}>Showcase</Text>}
                        </View>
                      </View>
                      <Text style={styles.reprintPrice}>{formatCentsUsd(repPrice)}</Text>
                    </Pressable>
                  );
                })}
              </View>
            )}

            {/* Artist attribution (WotC Fan Content Policy) */}
            <Text style={styles.artistFooter}>Ilustración: {card.artist} · Precios USD ref. Card Kingdom</Text>
          </>
        ) : (
          <View style={styles.emptyBox}>
            <Text style={styles.setLine}>Toca una carta detectada para inspeccionarla.</Text>
          </View>
        )}
      </BottomSheetScrollView>
    </BottomSheet>
  );
};

const styles = StyleSheet.create({
  sheetContainer: { zIndex: 40, elevation: 40 },
  sheetBg: { backgroundColor: '#111827' },
  handle: { backgroundColor: '#4B5563' },
  scroll: { flex: 1 },
  scrollContent: { paddingHorizontal: 16, paddingBottom: 72, paddingTop: 4 },
  headerRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 12 },
  titleBlock: { flex: 1, paddingRight: 12 },
  cardName: { color: '#F9FAFB', fontSize: 19, fontWeight: '800' },
  setLine: { color: '#9CA3AF', fontSize: 12, marginTop: 2 },
  retailBig: { color: '#FBBF24', fontSize: 22, fontWeight: '800', fontVariant: ['tabular-nums'] },
  tagRow: { flexDirection: 'row', gap: 6, marginTop: 5, flexWrap: 'wrap' },
  tag: { color: '#93C5FD', backgroundColor: '#1E3A8A', fontSize: 10, paddingHorizontal: 7, paddingVertical: 2, borderRadius: 6, overflow: 'hidden' },
  tagSmall: { color: '#BFDBFE', backgroundColor: '#1E293B', fontSize: 9, paddingHorizontal: 5, paddingVertical: 1, borderRadius: 4, overflow: 'hidden' },
  finishRow: { flexDirection: 'row', gap: 8, marginBottom: 12 },
  finishBtn: { flex: 1, borderRadius: 10, borderWidth: 1, borderColor: '#374151', backgroundColor: '#1F2937', paddingVertical: 8, alignItems: 'center' },
  finishBtnActive: { borderColor: '#3B82F6', backgroundColor: '#1E3A8A' },
  finishBtnDisabled: { opacity: 0.35 },
  finishText: { color: '#E5E7EB', fontWeight: '700', fontSize: 12 },
  finishTextActive: { color: '#FFFFFF' },
  finishTextDisabled: { color: '#6B7280' },
  finishPrice: { color: '#CBD5E1', fontSize: 11, marginTop: 2, fontVariant: ['tabular-nums'] },
  buylistBox: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', backgroundColor: '#1F2937', borderRadius: 10, paddingHorizontal: 12, paddingVertical: 10, marginBottom: 12 },
  buylistLabel: { color: '#9CA3AF', fontSize: 12 },
  buylistValue: { color: '#4ADE80', fontWeight: '800', fontSize: 14, fontVariant: ['tabular-nums'] },
  buylistInactive: { color: '#6B7280', fontSize: 12, fontStyle: 'italic' },
  ocrBox: { marginBottom: 12 },
  ocrBtn: { backgroundColor: '#0F766E', borderRadius: 10, paddingVertical: 9, alignItems: 'center' },
  ocrBtnText: { color: '#F0FDFA', fontWeight: '700', fontSize: 12 },
  ocrStatus: { color: '#99F6E4', fontSize: 11, marginTop: 5, textAlign: 'center' },
  reprintsSection: { marginTop: 4 },
  sectionTitle: { color: '#E5E7EB', fontWeight: '700', fontSize: 13, marginBottom: 8 },
  reprintRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', backgroundColor: '#1F2937', borderRadius: 9, paddingHorizontal: 10, paddingVertical: 8, marginBottom: 6, borderWidth: 1, borderColor: 'transparent' },
  reprintRowActive: { borderColor: '#3B82F6', backgroundColor: '#172554' },
  reprintInfo: { flex: 1, paddingRight: 8 },
  reprintSet: { color: '#F3F4F6', fontSize: 12, fontWeight: '600' },
  reprintPrice: { color: '#F8FAFC', fontSize: 13, fontWeight: '700', fontVariant: ['tabular-nums'] },
  artistFooter: { color: '#6B7280', fontSize: 11, marginTop: 14, textAlign: 'center' },
  emptyBox: { paddingVertical: 24, alignItems: 'center' }
});

export const CardInspectorSheet = memo(CardInspectorSheetComponent);
