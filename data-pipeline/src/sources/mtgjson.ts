import { createReadStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createGunzip } from 'node:zlib';
import type { FinishPriceSlot, PriceBundle } from '../types.js';
import { parseUsdToCents } from '../utils/cents.js';
import { downloadToFile } from '../utils/http.js';

export const MTGJSON_ALL_PRICES_TODAY_URL =
  'https://mtgjson.com/api/v5/AllPricesToday.json.gz';
export const MTGJSON_ALL_IDENTIFIERS_URL =
  'https://mtgjson.com/api/v5/AllIdentifiers.json.gz';

export interface MtgjsonCkSection {
  retail?: {
    normal?: Record<string, number>;
    foil?: Record<string, number>;
    etched?: Record<string, number>;
  };
  buylist?: {
    normal?: Record<string, number>;
    foil?: Record<string, number>;
    etched?: Record<string, number>;
  };
  currency?: string;
}

interface MtgjsonAllPricesPayload {
  meta?: { date?: string };
  data?: Record<string, { paper?: { cardkingdom?: MtgjsonCkSection } }>;
}

function latestPriceCents(byDate: Record<string, number> | undefined): number | null {
  if (!byDate) return null;
  let latestDate = '';
  let latestVal: number | undefined;
  for (const [date, val] of Object.entries(byDate)) {
    if (date >= latestDate) {
      latestDate = date;
      latestVal = val;
    }
  }
  return parseUsdToCents(latestVal);
}

/**
 * Converts an MTGJSON paper.cardkingdom section into a PriceBundle.
 * NOTE: MTGJSON AllPricesToday does NOT expose qty_buying, so buylistQtyKnown is explicitly false
 * and positive buylist prices reported by MTGJSON are preserved without discarding them.
 */
export function buildBundleFromMtgjson(
  scryfallId: string,
  ckSection: MtgjsonCkSection
): PriceBundle | null {
  const normalRetail = latestPriceCents(ckSection.retail?.normal);
  const normalBuy = latestPriceCents(ckSection.buylist?.normal);
  const foilRetail = latestPriceCents(ckSection.retail?.foil);
  const foilBuy = latestPriceCents(ckSection.buylist?.foil);
  const etchedRetail = latestPriceCents(ckSection.retail?.etched);
  const etchedBuy = latestPriceCents(ckSection.buylist?.etched);

  const makeSlot = (retail: number | null, buy: number | null): FinishPriceSlot | null => {
    if (retail === null && buy === null) return null;
    return {
      retailCents: retail,
      buylistCents: buy,
      qtyRetail: 0,
      qtyBuying: null,
      isStandardVariation: true,
      ckEntryId: null
    };
  };

  const normal = makeSlot(normalRetail, normalBuy);
  const foil = makeSlot(foilRetail, foilBuy);
  const etched = makeSlot(etchedRetail, etchedBuy);

  if (normal === null && foil === null && etched === null) {
    return null;
  }

  return {
    scryfallId: scryfallId.toLowerCase(),
    normal,
    foil,
    etched,
    buylistQtyKnown: false
  };
}

/**
 * Streaming parser for MTGJSON AllIdentifiers.json.gz (~238 MB gz, >1 GB raw)
 * extracting ONLY uuid -> scryfallId without loading the entire JSON document into memory.
 */
export async function streamMtgjsonUuidToScryfallMap(
  gzPath: string
): Promise<Map<string, string>> {
  const uuidToScryfall = new Map<string, string>();
  const stream = createReadStream(gzPath).pipe(createGunzip());

  let inData = false;
  let depth = 0;
  let inString = false;
  let escape = false;
  let currentKey = '';
  let readingKey = false;
  let currentUuid = '';
  let currentObjChars: string[] = [];
  let pendingKey = '';
  let capturingKey = false;
  let afterColonAtDepth1 = false;

  const scryfallIdRe = /"scryfallId"\s*:\s*"([0-9a-fA-F-]{36})"/;

  const flushEntry = () => {
    if (currentUuid.length > 0 && currentObjChars.length > 0) {
      const chunk = currentObjChars.join('');
      const match = scryfallIdRe.exec(chunk);
      if (match?.[1]) {
        uuidToScryfall.set(currentUuid, match[1].toLowerCase());
      }
    }
    currentUuid = '';
    currentObjChars = [];
  };

  for await (const rawChunk of stream) {
    const str = (rawChunk as Buffer).toString('utf8');
    for (let i = 0; i < str.length; i++) {
      const ch = str[i]!;

      if (inData && depth >= 2) {
        currentObjChars.push(ch);
      }

      if (inString) {
        if (escape) {
          if (readingKey || capturingKey) currentKey += ch;
          escape = false;
        } else if (ch === '\\') {
          escape = true;
        } else if (ch === '"') {
          inString = false;
          if (readingKey) {
            readingKey = false;
            pendingKey = currentKey;
            currentKey = '';
          } else if (capturingKey) {
            capturingKey = false;
            pendingKey = currentKey;
            currentKey = '';
          }
        } else if (readingKey || capturingKey) {
          currentKey += ch;
        }
        continue;
      }

      if (ch === '"') {
        inString = true;
        if (depth === 1 && !inData) {
          readingKey = true;
          currentKey = '';
        } else if (inData && depth === 1) {
          capturingKey = true;
          currentKey = '';
        }
        continue;
      }

      if (!inData) {
        if (ch === '{') {
          depth++;
          if (depth === 2 && pendingKey === 'data') {
            inData = true;
            depth = 1; // Treat `data` object root as depth 1
            pendingKey = '';
          }
        } else if (ch === '}') {
          depth--;
        }
        continue;
      }

      // Inside `data` object (depth 1 = keys are MTGJSON UUIDs)
      if (ch === ':' && depth === 1) {
        afterColonAtDepth1 = true;
        continue;
      }
      if (ch === '{') {
        if (depth === 1 && afterColonAtDepth1) {
          currentUuid = pendingKey;
          currentObjChars = ['{'];
          afterColonAtDepth1 = false;
          pendingKey = '';
        }
        depth++;
      } else if (ch === '}') {
        depth--;
        if (depth === 1 && currentUuid.length > 0) {
          flushEntry();
        } else if (depth === 0) {
          // End of `data` object
          return uuidToScryfall;
        }
      }
    }
  }

  return uuidToScryfall;
}

export async function fetchMtgjsonFallbackPrices(options: {
  tmpDir: string;
  useCache: boolean;
  skipDownload: boolean;
}): Promise<{
  pricesByScryfallId: Map<string, PriceBundle>;
  date: string | null;
  mappedCount: number;
}> {
  const pricesGzPath = join(options.tmpDir, 'AllPricesToday.json.gz');
  const idsGzPath = join(options.tmpDir, 'AllIdentifiers.json.gz');

  if (!options.skipDownload) {
    await downloadToFile(MTGJSON_ALL_PRICES_TODAY_URL, pricesGzPath, {
      useCache: options.useCache,
      timeoutMs: 120_000,
      headers: { Accept: 'application/octet-stream' }
    });
    await downloadToFile(MTGJSON_ALL_IDENTIFIERS_URL, idsGzPath, {
      useCache: options.useCache,
      timeoutMs: 420_000,
      headers: { Accept: 'application/octet-stream' }
    });
  }

  console.log('[mtgjson] streaming AllIdentifiers.json.gz for uuid -> scryfallId map...');
  const uuidToScryfall = await streamMtgjsonUuidToScryfallMap(idsGzPath);
  console.log(`[mtgjson] mapped ${uuidToScryfall.size} MTGJSON UUIDs to Scryfall IDs`);

  const gzBuf = await readFile(pricesGzPath);
  const { gunzipSync } = await import('node:zlib');
  const payload = JSON.parse(gunzipSync(gzBuf).toString('utf8')) as MtgjsonAllPricesPayload;

  const pricesByScryfallId = new Map<string, PriceBundle>();
  if (payload.data) {
    for (const [uuid, entry] of Object.entries(payload.data)) {
      const ck = entry.paper?.cardkingdom;
      if (!ck) continue;
      const scryfallId = uuidToScryfall.get(uuid);
      if (!scryfallId) continue;
      const bundle = buildBundleFromMtgjson(scryfallId, ck);
      if (bundle) {
        pricesByScryfallId.set(scryfallId, bundle);
      }
    }
  }

  console.log(`[mtgjson] built ${pricesByScryfallId.size} Card Kingdom fallback price bundles`);
  return {
    pricesByScryfallId,
    date: payload.meta?.date ?? null,
    mappedCount: pricesByScryfallId.size
  };
}
