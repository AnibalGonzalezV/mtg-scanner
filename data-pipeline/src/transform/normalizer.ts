import type {
  CardFinish,
  NormalizedCardRow,
  PriceBundle,
  PriceSource,
  ScryfallCardRaw
} from '../types.js';

/**
 * True visual double-faced card (both faces have distinct card images to embed in USearch).
 * Split, flip, and adventure cards share a single physical front face => is_dfc = 0.
 */
export function isVisualDfc(card: ScryfallCardRaw): boolean {
  if (!Array.isArray(card.card_faces) || card.card_faces.length < 2) {
    return false;
  }
  const face0 = card.card_faces[0];
  const face1 = card.card_faces[1];
  return Boolean(face0?.image_uris && face1?.image_uris);
}

/**
 * Computes art_group_id for grouping identical-art reprints in the Bottom Sheet.
 * Prefers illustration_id (face 0 for DFCs), falling back to oracle_id or scryfall_id.
 */
export function resolveArtGroupId(card: ScryfallCardRaw): string {
  if (card.illustration_id && card.illustration_id.length > 0) {
    return card.illustration_id;
  }
  const face0Illustration = card.card_faces?.[0]?.illustration_id;
  if (face0Illustration && face0Illustration.length > 0) {
    return face0Illustration;
  }
  if (card.oracle_id && card.oracle_id.length > 0) {
    return card.oracle_id;
  }
  return card.id;
}

export function resolveArtist(card: ScryfallCardRaw): string {
  if (card.artist && card.artist.trim().length > 0) {
    return card.artist.trim();
  }
  const face0Artist = card.card_faces?.[0]?.artist;
  if (face0Artist && face0Artist.trim().length > 0) {
    return face0Artist.trim();
  }
  return 'Unknown';
}

export function resolveDefaultFinish(
  card: ScryfallCardRaw,
  priceNormal: number | null,
  priceFoil: number | null,
  priceEtched: number | null
): CardFinish {
  if (priceNormal !== null) return 'normal';
  if (priceFoil !== null) return 'foil';
  if (priceEtched !== null) return 'etched';

  const finishes = Array.isArray(card.finishes) ? card.finishes : [];
  if (finishes.includes('nonfoil')) return 'normal';
  if (finishes.includes('foil')) return 'foil';
  if (finishes.includes('etched')) return 'etched';
  return 'normal';
}

function sanitizeBuylistForSource(
  cents: number | null | undefined,
  qtyBuying: number | null | undefined,
  priceSource: PriceSource
): number | null {
  if (cents === null || cents === undefined || cents <= 0) {
    return null;
  }
  if (priceSource === 'cardkingdom_api_v2') {
    // Card Kingdom API v2 exposes qty_buying; suppress inactive buylist rows (e.g. $0.01 with qty_buying 0)
    if (qtyBuying === null || qtyBuying === undefined || qtyBuying <= 0) {
      return null;
    }
  }
  // In mtgjson_fallback, qty_buying does not exist: preserve positive buylist prices reported by MTGJSON.
  return cents;
}

export function normalizeCard(
  card: ScryfallCardRaw,
  stableId: number,
  priceBundle: PriceBundle | null,
  priceSource: PriceSource,
  updatedAtEpoch: number
): NormalizedCardRow {
  const frameEffects = Array.isArray(card.frame_effects) ? card.frame_effects : [];

  const isBorderless: 0 | 1 =
    card.border_color === 'borderless' || frameEffects.includes('borderless') ? 1 : 0;
  const isRetro: 0 | 1 =
    card.frame === '1993' || card.frame === '1997' || card.frame === 'old' ? 1 : 0;
  const isShowcase: 0 | 1 = frameEffects.includes('showcase') ? 1 : 0;

  const priceNormal = priceBundle?.normal?.retailCents ?? null;
  const priceFoil = priceBundle?.foil?.retailCents ?? null;
  const priceEtched = priceBundle?.etched?.retailCents ?? null;

  const buylistNormal = sanitizeBuylistForSource(
    priceBundle?.normal?.buylistCents,
    priceBundle?.normal?.qtyBuying,
    priceSource
  );
  const buylistFoil = sanitizeBuylistForSource(
    priceBundle?.foil?.buylistCents,
    priceBundle?.foil?.qtyBuying,
    priceSource
  );
  const buylistEtched = sanitizeBuylistForSource(
    priceBundle?.etched?.buylistCents,
    priceBundle?.etched?.qtyBuying,
    priceSource
  );

  return {
    id: stableId,
    scryfall_id: card.id.toLowerCase(),
    oracle_id: card.oracle_id ? card.oracle_id.toLowerCase() : null,
    art_group_id: resolveArtGroupId(card).toLowerCase(),
    name: card.name,
    set_code: card.set.toUpperCase(),
    set_name: card.set_name,
    collector_number: card.collector_number,
    rarity: card.rarity.slice(0, 1).toLowerCase(),
    layout: card.layout,
    is_dfc: isVisualDfc(card) ? 1 : 0,
    frame_version: card.frame,
    is_borderless: isBorderless,
    is_retro: isRetro,
    is_showcase: isShowcase,
    artist: resolveArtist(card),
    default_finish: resolveDefaultFinish(card, priceNormal, priceFoil, priceEtched),
    price_normal_cents: priceNormal,
    price_foil_cents: priceFoil,
    price_etched_cents: priceEtched,
    buylist_normal_cents: buylistNormal,
    buylist_foil_cents: buylistFoil,
    buylist_etched_cents: buylistEtched,
    updated_at: updatedAtEpoch
  };
}
