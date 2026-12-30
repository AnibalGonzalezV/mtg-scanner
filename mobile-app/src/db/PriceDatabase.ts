import { open, type DB } from '@op-engineering/op-sqlite';
import type { CardPriceRecord, FinishChoice } from '../types/models';

const CARD_SELECT_SQL = `
  SELECT c.id, c.name, s.code AS set_code, s.name AS set_name, c.collector_number,
         a.name AS artist, c.art_group_id,
         c.is_borderless, c.is_retro, c.is_showcase, c.default_finish,
         c.price_normal_cents, c.price_foil_cents, c.price_etched_cents,
         c.buylist_normal_cents, c.buylist_foil_cents, c.buylist_etched_cents,
         (SELECT COUNT(*) FROM cards c2 WHERE c2.art_group_id = c.art_group_id) AS same_art_count
  FROM cards c
  JOIN sets s ON s.id = c.set_id
  JOIN artists a ON a.id = c.artist_id
`;

function mapRow(row: Record<string, unknown>): CardPriceRecord {
  const finishRaw = String(row.default_finish ?? 'normal');
  const defaultFinish: FinishChoice =
    finishRaw === 'foil' || finishRaw === 'etched' ? finishRaw : 'normal';
  return {
    id: Number(row.id),
    name: String(row.name),
    setCode: String(row.set_code),
    setName: String(row.set_name),
    collectorNumber: String(row.collector_number ?? ''),
    artist: String(row.artist),
    artGroupId: Number(row.art_group_id),
    isBorderless: Number(row.is_borderless ?? 0) === 1,
    isRetro: Number(row.is_retro ?? 0) === 1,
    isShowcase: Number(row.is_showcase ?? 0) === 1,
    defaultFinish,
    priceNormalCents: row.price_normal_cents === null || row.price_normal_cents === undefined ? null : Number(row.price_normal_cents),
    priceFoilCents: row.price_foil_cents === null || row.price_foil_cents === undefined ? null : Number(row.price_foil_cents),
    priceEtchedCents: row.price_etched_cents === null || row.price_etched_cents === undefined ? null : Number(row.price_etched_cents),
    buylistNormalCents: row.buylist_normal_cents === null || row.buylist_normal_cents === undefined ? null : Number(row.buylist_normal_cents),
    buylistFoilCents: row.buylist_foil_cents === null || row.buylist_foil_cents === undefined ? null : Number(row.buylist_foil_cents),
    buylistEtchedCents: row.buylist_etched_cents === null || row.buylist_etched_cents === undefined ? null : Number(row.buylist_etched_cents),
    sameArtCount: Number(row.same_art_count ?? 1)
  };
}

/**
 * Local read-only SQLite wrapper over Phase 1 compact schema (`cards JOIN sets JOIN artists`).
 * Supports atomic hot-swap (`hotSwapTo`), art_group_id reprint lookup, and OCR set/collector lookup.
 */
export class PriceDatabase {
  private db: DB | null = null;
  private cache = new Map<number, CardPriceRecord>();
  private readonly maxCache = 256;
  private activeFileName: string | null = null;
  public cardCount = 0;

  getActiveFileName(): string | null {
    return this.activeFileName;
  }

  async openAt(
    name: string,
    location: string
  ): Promise<{ ok: boolean; cardCount: number; sampleMs: number; schemaVersion: number }> {
    const db = open({ name, location });
    try {
      const check = await db.execute('PRAGMA quick_check;');
      const quickStatus = String(check.rows?.[0]?.quick_check ?? '');
      if (quickStatus !== 'ok') {
        throw new Error(`SQLite quick_check failed: ${quickStatus}`);
      }

      const schemaRes = await db.execute("SELECT value FROM meta WHERE key = 'schema_version';");
      const schemaVersion = Number(schemaRes.rows?.[0]?.value ?? 0);

      const cntRes = await db.execute('SELECT COUNT(*) AS cnt FROM cards;');
      const cardCount = Number(cntRes.rows?.[0]?.cnt ?? 0);

      // Swap handles only AFTER the new database passes validation
      const oldDb = this.db;
      this.db = db;
      this.activeFileName = name;
      this.cardCount = cardCount;
      this.cache.clear();
      oldDb?.close();

      // Benchmark a real 9-card JOIN batch query on-device
      const sampleIdsRes = await db.execute('SELECT id FROM cards ORDER BY id LIMIT 9 OFFSET 10000;');
      const ids = (sampleIdsRes.rows ?? []).map((r) => Number(r.id)).filter((n) => n > 0);
      let sampleMs = 0;
      if (ids.length > 0) {
        const t0 = performance.now();
        await this.getCardsBatch(ids);
        sampleMs = performance.now() - t0;
      }
      return { ok: true, cardCount, sampleMs, schemaVersion };
    } catch (err) {
      db.close();
      throw err;
    }
  }

  async hotSwapTo(newName: string, location: string): Promise<{ cardCount: number; schemaVersion: number }> {
    const res = await this.openAt(newName, location);
    return { cardCount: res.cardCount, schemaVersion: res.schemaVersion };
  }

  getCached(cardId: number): CardPriceRecord | undefined {
    return this.cache.get(cardId);
  }

  async getCardById(cardId: number): Promise<CardPriceRecord | null> {
    const hit = this.cache.get(cardId);
    if (hit) return hit;
    const rows = await this.getCardsBatch([cardId]);
    return rows[0] ?? null;
  }

  async getCardsBatch(cardIds: number[]): Promise<CardPriceRecord[]> {
    if (!this.db || cardIds.length === 0) return [];

    const missing: number[] = [];
    const results: CardPriceRecord[] = [];
    for (const id of cardIds) {
      const hit = this.cache.get(id);
      if (hit) {
        results.push(hit);
      } else {
        missing.push(id);
      }
    }

    if (missing.length > 0) {
      const placeholders = missing.map(() => '?').join(', ');
      const res = await this.db.execute(
        `${CARD_SELECT_SQL} WHERE c.id IN (${placeholders});`,
        missing
      );
      for (const row of res.rows ?? []) {
        const rec = mapRow(row as Record<string, unknown>);
        if (this.cache.size >= this.maxCache) {
          const oldest = this.cache.keys().next().value;
          if (oldest !== undefined) this.cache.delete(oldest);
        }
        this.cache.set(rec.id, rec);
        results.push(rec);
      }
    }

    return results;
  }

  /** Fast lookup for "¿Otra edición?" Bottom Sheet selector using idx_cards_art_group. */
  async getSameArtReprints(artGroupId: number, limit = 40): Promise<CardPriceRecord[]> {
    if (!this.db) return [];
    const res = await this.db.execute(
      `${CARD_SELECT_SQL}
       WHERE c.art_group_id = ?
       ORDER BY COALESCE(c.price_normal_cents, c.price_foil_cents, c.price_etched_cents, 0) DESC
       LIMIT ?;`,
      [artGroupId, limit]
    );
    return (res.rows ?? []).map((r) => mapRow(r as Record<string, unknown>));
  }

  /** Lookup for Phase 5 ML Kit OCR disambiguation using idx_cards_set_collector. */
  async findBySetCollector(setCode: string, collectorNumber: string): Promise<CardPriceRecord | null> {
    if (!this.db || !setCode || !collectorNumber) return null;
    const normSet = setCode.trim().toUpperCase();
    const normColl = collectorNumber.trim().replace(/^0+(?=\d)/, '');
    const res = await this.db.execute(
      `${CARD_SELECT_SQL}
       WHERE s.code = ? AND (c.collector_number = ? OR c.collector_number = ?)
       LIMIT 1;`,
      [normSet, collectorNumber.trim(), normColl]
    );
    const first = res.rows?.[0];
    return first ? mapRow(first as Record<string, unknown>) : null;
  }

  /** Finds a real card with multiple same-art reprints (Sol Ring / Lightning Bolt / Command Tower) for dev inspector testing. */
  async findSampleReprintCard(): Promise<CardPriceRecord | null> {
    if (!this.db) return null;
    for (const name of ['Sol Ring', 'Lightning Bolt', 'Command Tower']) {
      const res = await this.db.execute(
        `${CARD_SELECT_SQL}
         WHERE c.name = ?
           AND c.price_normal_cents IS NOT NULL
           AND c.price_foil_cents IS NOT NULL
           AND (SELECT COUNT(*) FROM cards c2 WHERE c2.art_group_id = c.art_group_id) > 1
         LIMIT 1;`,
        [name]
      );
      const row = res.rows?.[0];
      if (row) return mapRow(row as Record<string, unknown>);
    }
    const fallback = await this.db.execute(
      `${CARD_SELECT_SQL}
       WHERE c.price_normal_cents IS NOT NULL
         AND (SELECT COUNT(*) FROM cards c2 WHERE c2.art_group_id = c.art_group_id) > 1
       LIMIT 1;`
    );
    const row = fallback.rows?.[0];
    return row ? mapRow(row as Record<string, unknown>) : null;
  }

  /** Validates a staging sqlite file in a temporary read-only connection before atomic pointer swap. */
  static async verifyCandidateDatabase(
    name: string,
    location: string,
    expectedSchemaVersion = 1,
    minCards = 80000
  ): Promise<{ ok: boolean; cardCount: number; schemaVersion: number; reason?: string }> {
    const db = open({ name, location });
    try {
      const check = await db.execute('PRAGMA quick_check;');
      if (String(check.rows?.[0]?.quick_check ?? '') !== 'ok') {
        return { ok: false, cardCount: 0, schemaVersion: 0, reason: 'PRAGMA quick_check failed' };
      }
      const schemaRes = await db.execute("SELECT value FROM meta WHERE key = 'schema_version';");
      const schemaVersion = Number(schemaRes.rows?.[0]?.value ?? 0);
      if (schemaVersion !== expectedSchemaVersion) {
        return {
          ok: false,
          cardCount: 0,
          schemaVersion,
          reason: `Incompatible schema_version=${schemaVersion} (expected ${expectedSchemaVersion})`
        };
      }
      const cntRes = await db.execute('SELECT COUNT(*) AS cnt FROM cards;');
      const cardCount = Number(cntRes.rows?.[0]?.cnt ?? 0);
      if (cardCount <= minCards) {
        return {
          ok: false,
          cardCount,
          schemaVersion,
          reason: `Card count ${cardCount} <= minimum threshold ${minCards}`
        };
      }
      return { ok: true, cardCount, schemaVersion };
    } catch (err) {
      return { ok: false, cardCount: 0, schemaVersion: 0, reason: (err as Error).message };
    } finally {
      db.close();
    }
  }

  close(): void {
    this.db?.close();
    this.db = null;
    this.activeFileName = null;
    this.cache.clear();
  }
}

export const priceDb = new PriceDatabase();
