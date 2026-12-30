import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { CardFinish, CardKingdomRawEntry, FinishPriceSlot, PriceBundle } from '../types.js';
import { parseCkBoolean, parseUsdToCents } from '../utils/cents.js';
import { downloadToFile } from '../utils/http.js';

export const CARD_KINGDOM_PRICELIST_URL =
  'https://api.cardkingdom.com/api/v2/pricelist';

export interface CardKingdomPayload {
  meta?: {
    created_at?: string;
    base_url?: string;
  };
  data?: CardKingdomRawEntry[];
}

export interface CardKingdomFetchResult {
  pricesByScryfallId: Map<string, PriceBundle>;
  pricesByCkId: Map<number, { finish: CardFinish; slot: FinishPriceSlot }>;
  ckCreatedAt: string | null;
  rawEntriesCount: number;
  mappedScryfallCount: number;
  unmappedScryfallCount: number;
  collidedEntriesCount: number;
}

function detectFinish(entry: CardKingdomRawEntry): CardFinish {
  const variation = (entry.variation ?? '').toLowerCase();
  const sku = (entry.sku ?? '').toLowerCase();
  const url = (entry.url ?? '').toLowerCase();

  // Detect etched foil variants across variation/sku/url markers
  if (
    variation.includes('etched') ||
    sku.includes('-etch') ||
    sku.endsWith('fe') ||
    url.includes('foil-etched')
  ) {
    return 'etched';
  }
  if (parseCkBoolean(entry.is_foil)) {
    return 'foil';
  }
  return 'normal';
}

function isStandardVariation(entry: CardKingdomRawEntry, finish: CardFinish): boolean {
  const variation = (entry.variation ?? '').trim().toLowerCase();
  if (variation.length === 0) return true;
  if (finish === 'etched' && (variation === 'foil etched' || variation === 'etched')) {
    return true;
  }
  return false;
}

function extractRetailNmCents(entry: CardKingdomRawEntry): number | null {
  const nm = parseUsdToCents(entry.condition_values?.nm_price);
  if (nm !== null) return nm;
  return parseUsdToCents(entry.price_retail);
}

/**
 * In Card Kingdom API v2, price_buy is often "0.01" with qty_buying: 0 when CK is NOT buying.
 * Treat qty_buying <= 0 as NULL so the app never displays a bogus $0.01 buylist offer.
 */
function extractVerifiedBuylistCents(entry: CardKingdomRawEntry): number | null {
  const qtyBuying = typeof entry.qty_buying === 'number' ? entry.qty_buying : 0;
  if (qtyBuying <= 0) {
    return null;
  }
  return parseUsdToCents(entry.price_buy);
}

function shouldReplaceSlot(existing: FinishPriceSlot | null, candidate: FinishPriceSlot): boolean {
  if (existing === null) return true;
  if (candidate.isStandardVariation !== existing.isStandardVariation) {
    return candidate.isStandardVariation;
  }
  // Prefer entries that actually carry a retail price
  const candHasRetail = candidate.retailCents !== null;
  const existHasRetail = existing.retailCents !== null;
  if (candHasRetail !== existHasRetail) {
    return candHasRetail;
  }
  if (candidate.qtyRetail !== existing.qtyRetail) {
    return candidate.qtyRetail > existing.qtyRetail;
  }
  // Deterministic tie-break by lowest CK entry id
  return (candidate.ckEntryId ?? Number.MAX_SAFE_INTEGER) <
    (existing.ckEntryId ?? Number.MAX_SAFE_INTEGER);
}

export function consolidateCardKingdomEntries(
  entries: ReadonlyArray<CardKingdomRawEntry>
): Omit<CardKingdomFetchResult, 'ckCreatedAt'> {
  const pricesByScryfallId = new Map<string, PriceBundle>();
  const pricesByCkId = new Map<number, { finish: CardFinish; slot: FinishPriceSlot }>();

  let unmappedScryfallCount = 0;
  let collidedEntriesCount = 0;

  for (const entry of entries) {
    const finish = detectFinish(entry);
    const retailCents = extractRetailNmCents(entry);
    const qtyBuying = typeof entry.qty_buying === 'number' ? entry.qty_buying : 0;
    const buylistCents = extractVerifiedBuylistCents(entry);
    const qtyRetail = typeof entry.qty_retail === 'number' ? entry.qty_retail : 0;

    const slot: FinishPriceSlot = {
      retailCents,
      buylistCents,
      qtyRetail,
      qtyBuying,
      isStandardVariation: isStandardVariation(entry, finish),
      ckEntryId: typeof entry.id === 'number' ? entry.id : null
    };

    if (typeof entry.id === 'number') {
      pricesByCkId.set(entry.id, { finish, slot });
    }

    const rawScryfallId = typeof entry.scryfall_id === 'string' ? entry.scryfall_id.trim() : '';
    if (rawScryfallId.length === 0) {
      unmappedScryfallCount++;
      continue;
    }

    const scryfallId = rawScryfallId.toLowerCase();
    let bundle = pricesByScryfallId.get(scryfallId);
    if (!bundle) {
      bundle = {
        scryfallId,
        normal: null,
        foil: null,
        etched: null,
        buylistQtyKnown: true
      };
      pricesByScryfallId.set(scryfallId, bundle);
    }

    const existing = bundle[finish];
    if (existing !== null) {
      collidedEntriesCount++;
    }
    if (shouldReplaceSlot(existing, slot)) {
      bundle[finish] = slot;
    }
  }

  return {
    pricesByScryfallId,
    pricesByCkId,
    rawEntriesCount: entries.length,
    mappedScryfallCount: pricesByScryfallId.size,
    unmappedScryfallCount,
    collidedEntriesCount
  };
}

export async function fetchCardKingdomPrices(options: {
  tmpDir: string;
  useCache: boolean;
  skipDownload: boolean;
}): Promise<CardKingdomFetchResult> {
  const destPath = join(options.tmpDir, 'ck_pricelist.json');

  if (!options.skipDownload) {
    const downloaded = await downloadToFile(CARD_KINGDOM_PRICELIST_URL, destPath, {
      useCache: options.useCache,
      timeoutMs: 120_000,
      retries: 3
    });
    console.log(`[cardkingdom] ${downloaded ? 'downloaded' : 'cached'} pricelist JSON`);
  }

  const rawText = await readFile(destPath, 'utf8');
  const payload = JSON.parse(rawText) as CardKingdomPayload;
  if (!Array.isArray(payload.data) || payload.data.length === 0) {
    throw new Error('Card Kingdom API v2 returned empty or invalid data array');
  }

  const consolidated = consolidateCardKingdomEntries(payload.data);
  console.log(
    `[cardkingdom] parsed ${consolidated.rawEntriesCount} rows -> ${consolidated.mappedScryfallCount} unique scryfall_ids ` +
      `(unmapped=${consolidated.unmappedScryfallCount}, collisions_resolved=${consolidated.collidedEntriesCount})`
  );

  return {
    ...consolidated,
    ckCreatedAt: payload.meta?.created_at ?? null
  };
}
