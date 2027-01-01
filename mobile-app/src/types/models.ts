export type TrackStatus = 0 | 1 | 2; // 0=SCANNING, 1=LOW_CONFIDENCE, 2=LOCKED
export type FinishChoice = 'normal' | 'foil' | 'etched';

export interface RawTrack {
  trackId: number;
  cardId: number;
  faceIndex: number;
  status: TrackStatus;
  score: number;
  cosineSim: number;
  corners: number[]; // 8 floats normalized [0..1]
}

export interface FrameScanResult {
  lane1Ms: number;
  lane2Ms: number;
  ramRssMb: number;
  queueDepth: number;
  skipped: boolean;
  tracks: RawTrack[];
}

export interface CardPriceRecord {
  id: number;
  name: string;
  setCode: string;
  setName: string;
  collectorNumber: string;
  artist: string;
  artGroupId: number;
  isBorderless: boolean;
  isRetro: boolean;
  isShowcase: boolean;
  defaultFinish: FinishChoice;
  priceNormalCents: number | null;
  priceFoilCents: number | null;
  priceEtchedCents: number | null;
  buylistNormalCents: number | null;
  buylistFoilCents: number | null;
  buylistEtchedCents: number | null;
  sameArtCount: number;
}

export interface TrackOverlayItem {
  trackId: number;
  cardId: number;
  status: TrackStatus;
  corners: number[];
  label: string;
  name?: string;
  tierColor: string;
  priceCents: number | null;
  hasSameArtReprints: boolean;
  selectedFinish: FinishChoice;
}

export interface CardSlotOverride {
  cardId: number;
  finish: FinishChoice;
}

export interface NativeTelemetry {
  detectorLoaded: boolean;
  embedderLoaded: boolean;
  indexVectors: number;
  lane1Ms: number;
  lane2Ms: number;
  ramRssMb: number;
  queueDepth: number;
  framesProcessed: number;
  cardsIdentified: number;
}

export interface CornerOcrResult {
  rawText: string;
  setCode: string;
  collectorNumber: string;
}

export function getFinishPriceCents(card: CardPriceRecord, finish: FinishChoice): number | null {
  if (finish === 'foil') return card.priceFoilCents;
  if (finish === 'etched') return card.priceEtchedCents;
  return card.priceNormalCents;
}

export function getFinishBuylistCents(card: CardPriceRecord, finish: FinishChoice): number | null {
  if (finish === 'foil') return card.buylistFoilCents;
  if (finish === 'etched') return card.buylistEtchedCents;
  return card.buylistNormalCents;
}

export function getEffectivePriceCents(card: CardPriceRecord, finish?: FinishChoice): number | null {
  if (finish) {
    const specific = getFinishPriceCents(card, finish);
    if (specific !== null) return specific;
  }
  if (card.defaultFinish === 'foil') return card.priceFoilCents ?? card.priceNormalCents ?? card.priceEtchedCents;
  if (card.defaultFinish === 'etched') return card.priceEtchedCents ?? card.priceFoilCents ?? card.priceNormalCents;
  return card.priceNormalCents ?? card.priceFoilCents ?? card.priceEtchedCents;
}

export function getPriceTierColor(cents: number | null): string {
  if (cents === null) return '#6B7280'; // gray (unknown)
  if (cents < 100) return '#6B7280';    // < $1.00 gray
  if (cents < 500) return '#F9FAFB';    // $1-$5 white
  if (cents < 2000) return '#F59E0B';   // $5-$20 gold
  return '#A855F7';                     // >= $20 mythic purple
}

export function formatCentsUsd(cents: number | null): string {
  if (cents === null) return '--';
  const dollars = Math.floor(cents / 100);
  const rem = Math.abs(cents % 100)
    .toString()
    .padStart(2, '0');
  return `$${dollars}.${rem}`;
}
