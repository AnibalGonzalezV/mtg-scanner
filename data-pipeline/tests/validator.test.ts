import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, describe, expect, it } from 'vitest';
import { buildPricesSqlite, SCHEMA_VERSION } from '../src/transform/sqlite-builder.js';
import type { GoldenCardExpectation, NormalizedCardRow } from '../src/types.js';
import { validatePricesDatabase } from '../src/validate/validator.js';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

function makeRow(overrides: Partial<NormalizedCardRow> = {}): NormalizedCardRow {
  return {
    id: 1,
    scryfall_id: '11111111-1111-4111-8111-111111111111',
    oracle_id: '22222222-2222-4222-8222-222222222222',
    art_group_id: '33333333-3333-4333-8333-333333333333',
    name: 'Sol Ring',
    set_code: 'CMM',
    set_name: 'Commander Masters',
    collector_number: '100',
    rarity: 'u',
    layout: 'normal',
    is_dfc: 0,
    frame_version: '2015',
    is_borderless: 0,
    is_retro: 0,
    is_showcase: 0,
    artist: 'Mike Bierek',
    default_finish: 'normal',
    price_normal_cents: 249,
    price_foil_cents: 599,
    price_etched_cents: null,
    buylist_normal_cents: 100,
    buylist_foil_cents: 250,
    buylist_etched_cents: null,
    updated_at: 1700000000,
    ...overrides
  };
}

describe('validator', () => {
  const rows: NormalizedCardRow[] = [
    makeRow({ id: 1, scryfall_id: '11111111-1111-4111-8111-111111111111', set_code: 'CMM' }),
    makeRow({ id: 2, scryfall_id: '11111111-1111-4111-8111-111111111112', set_code: 'LTC' })
  ];

  const golden: GoldenCardExpectation[] = [
    {
      label: 'Sol Ring CMM',
      category: 'same_art_reprint',
      scryfall_id: '11111111-1111-4111-8111-111111111111',
      expected_set_code: 'CMM',
      expected_name_contains: 'Sol Ring',
      min_art_group_count: 2,
      require_retail_price: true
    }
  ];

  it('passes cleanly for cardkingdom_api_v2 when buylist_qty_verified=1', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mtg-val-ck-'));
    tempDirs.push(dir);
    const dbPath = join(dir, 'prices.sqlite');

    await buildPricesSqlite(dbPath, rows, {
      schemaVersion: SCHEMA_VERSION,
      generatedAtUtc: '2026-12-30T00:00:00Z',
      priceSource: 'cardkingdom_api_v2',
      buylistQtyVerified: true,
      scryfallBulkUpdatedAt: '2026-12-30T00:00:00Z',
      ckCreatedAt: '2026-12-30 00:00:00',
      catalogCutoffDate: null,
      cardCount: rows.length
    });

    const report = await validatePricesDatabase({
      sqlitePath: dbPath,
      goldenExpectations: golden,
      minCards: 2,
      minCoveragePercent: 90,
      enforceGoldenMinCount: false
    });
    expect(report.ok).toBe(true);
    expect(report.buylistQtyVerified).toBe(true);
    expect(report.warnings).toHaveLength(0);

    // Verify compact normalized schema invariants directly
    const db = new DatabaseSync(dbPath, { readOnly: true });
    try {
      const setsCnt = db.prepare('SELECT COUNT(*) AS cnt FROM sets').get() as { cnt: number };
      const artistsCnt = db.prepare('SELECT COUNT(*) AS cnt FROM artists').get() as { cnt: number };
      expect(setsCnt.cnt).toBe(2);
      expect(artistsCnt.cnt).toBe(1);

      const indexes = db
        .prepare("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='cards'")
        .all() as Array<{ name: string }>;
      expect(indexes.map((i) => i.name).sort()).toEqual([
        'idx_cards_art_group',
        'idx_cards_set_collector'
      ]);

      const blobLen = db
        .prepare('SELECT LENGTH(scryfall_id) AS len, typeof(scryfall_id) AS t, typeof(art_group_id) AS agt FROM cards LIMIT 1')
        .get() as { len: number; t: string; agt: string };
      expect(blobLen).toEqual({ len: 16, t: 'blob', agt: 'integer' });
    } finally {
      db.close();
    }
  });

  it('passes cleanly without false failure for mtgjson_fallback when buylist_qty_verified=0', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mtg-val-mj-'));
    tempDirs.push(dir);
    const dbPath = join(dir, 'prices.sqlite');

    await buildPricesSqlite(dbPath, rows, {
      schemaVersion: SCHEMA_VERSION,
      generatedAtUtc: '2026-12-30T00:00:00Z',
      priceSource: 'mtgjson_fallback',
      buylistQtyVerified: false,
      scryfallBulkUpdatedAt: '2026-12-30T00:00:00Z',
      ckCreatedAt: '2026-12-30',
      catalogCutoffDate: null,
      cardCount: rows.length
    });

    const report = await validatePricesDatabase({
      sqlitePath: dbPath,
      goldenExpectations: golden,
      minCards: 2,
      minCoveragePercent: 90,
      enforceGoldenMinCount: false
    });
    expect(report.ok).toBe(true);
    expect(report.priceSource).toBe('mtgjson_fallback');
    expect(report.buylistQtyVerified).toBe(false);
    expect(report.warnings.some((w) => w.includes('qty_buying'))).toBe(true);
  });
});
