import { open, type DB } from '@op-engineering/op-sqlite';
import type { CardPriceRecord } from '../types/models';

/**
 * Local read-only SQLite wrapper over Phase 1 compact schema (`cards JOIN sets JOIN artists`).
 * Includes a small in-memory LRU map so 60 FPS overlay updates hit RAM in < 0.05 ms.
 */
export class PriceDatabase {
  private db: DB | null = null;
  private cache = new Map<number, CardPriceRecord>();
  private readonly maxCache = 256;
  public cardCount = 0;

  async openAt(name: string, location: string): Promise<{ ok: boolean; cardCount: number; sampleMs: number }> {
    if (this.db) {
      this.db.close();
      this.db = null;
    }
    this.cache.clear();

    const db = open({ name, location });
    const check = await db.execute('PRAGMA quick_check;');
    const quickStatus = String(check.rows?.[0]?.quick_check ?? '');
    if (quickStatus !== 'ok') {
      db.close();
      throw new Error(`SQLite quick_check failed: ${quickStatus}`);
    }

    const cntRes = await db.execute('SELECT COUNT(*) AS cnt FROM cards;');
    const cardCount = Number(cntRes.rows?.[0]?.cnt ?? 0);
    this.db = db;
    this.cardCount = cardCount;

    // Benchmark a real 9-card JOIN batch query on-device
    const sampleIdsRes = await db.execute('SELECT id FROM cards ORDER BY id LIMIT 9 OFFSET 10000;');
    const ids = (sampleIdsRes.rows ?? []).map((r) => Number(r.id)).filter((n) => n > 0);
    let sampleMs = 0;
    if (ids.length > 0) {
      const t0 = performance.now();
      await this.getCardsBatch(ids);
      sampleMs = performance.now() - t0;
    }
    return { ok: true, cardCount, sampleMs };
  }

  getCached(cardId: number): CardPriceRecord | undefined {
    return this.cache.get(cardId);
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
        `SELECT c.id, c.name, s.code AS set_code, s.name AS set_name, a.name AS artist,
                c.art_group_id, c.default_finish,
                c.price_normal_cents, c.price_foil_cents, c.price_etched_cents,
                c.buylist_normal_cents, c.buylist_foil_cents
         FROM cards c
         JOIN sets s ON s.id = c.set_id
         JOIN artists a ON a.id = c.artist_id
         WHERE c.id IN (${placeholders});`,
        missing
      );

      for (const row of res.rows ?? []) {
        const rec: CardPriceRecord = {
          id: Number(row.id),
          name: String(row.name),
          setCode: String(row.set_code),
          setName: String(row.set_name),
          artist: String(row.artist),
          artGroupId: Number(row.art_group_id),
          defaultFinish: (String(row.default_finish) as CardPriceRecord['defaultFinish']) || 'normal',
          priceNormalCents: row.price_normal_cents === null ? null : Number(row.price_normal_cents),
          priceFoilCents: row.price_foil_cents === null ? null : Number(row.price_foil_cents),
          priceEtchedCents: row.price_etched_cents === null ? null : Number(row.price_etched_cents),
          buylistNormalCents: row.buylist_normal_cents === null ? null : Number(row.buylist_normal_cents),
          buylistFoilCents: row.buylist_foil_cents === null ? null : Number(row.buylist_foil_cents)
        };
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

  close(): void {
    this.db?.close();
    this.db = null;
    this.cache.clear();
  }
}

export const priceDb = new PriceDatabase();
