import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import { DatabaseSync } from 'node:sqlite';
import {
  GoldenSuiteSchema,
  type GoldenCardExpectation,
  type PriceSource,
  type ValidationFailure,
  type ValidationReport
} from '../types.js';
import { bytesToUuid, uuidToBytes } from '../utils/uuid.js';

const NON_PLAYABLE_LAYOUTS = new Set([
  'token',
  'double_faced_token',
  'emblem',
  'art_series',
  'vanguard',
  'planar',
  'scheme'
]);

interface DbCardJoinedRow {
  id: number;
  scryfall_id: Uint8Array;
  art_group_id: number;
  name: string;
  set_code: string;
  set_name: string;
  collector_number: string;
  layout: string;
  is_dfc: number;
  is_borderless: number;
  is_retro: number;
  is_showcase: number;
  artist: string;
  default_finish: string;
  price_normal_cents: number | null;
  price_foil_cents: number | null;
  price_etched_cents: number | null;
  buylist_normal_cents: number | null;
  buylist_foil_cents: number | null;
  buylist_etched_cents: number | null;
}

export interface ValidateOptions {
  sqlitePath: string;
  goldenPath?: string;
  goldenExpectations?: GoldenCardExpectation[];
  minCards?: number;
  minCoveragePercent?: number;
  enforceGoldenMinCount?: boolean;
}

function readMetaMap(db: DatabaseSync): Map<string, string> {
  const rows = db.prepare('SELECT key, value FROM meta').all() as Array<{
    key: string;
    value: string;
  }>;
  return new Map(rows.map((r) => [r.key, r.value]));
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx]!;
}

export async function validatePricesDatabase(
  options: ValidateOptions
): Promise<ValidationReport> {
  const failures: ValidationFailure[] = [];
  const warnings: string[] = [];

  const minCards = options.minCards ?? 80_000;
  const minCoveragePercent = options.minCoveragePercent ?? 94;

  const db = new DatabaseSync(options.sqlitePath, { readOnly: true });
  try {
    // 1. SQLite integrity check
    const integrityRow = db.prepare('PRAGMA integrity_check;').get() as
      | { integrity_check: string }
      | undefined;
    if (integrityRow?.integrity_check !== 'ok') {
      failures.push({
        code: 'SQLITE_INTEGRITY',
        message: `PRAGMA integrity_check failed: ${integrityRow?.integrity_check ?? 'missing'}`
      });
    }

    // 2. Meta consistency & price_source-aware buylist_qty_verified check
    const meta = readMetaMap(db);
    const priceSourceRaw = meta.get('price_source') ?? '';
    const priceSource: PriceSource =
      priceSourceRaw === 'mtgjson_fallback' ? 'mtgjson_fallback' : 'cardkingdom_api_v2';
    if (priceSourceRaw !== 'cardkingdom_api_v2' && priceSourceRaw !== 'mtgjson_fallback') {
      failures.push({
        code: 'META_PRICE_SOURCE',
        message: `Invalid meta.price_source: "${priceSourceRaw}"`
      });
    }

    const buylistQtyFlag = meta.get('buylist_qty_verified');
    const buylistQtyVerified = buylistQtyFlag === '1';

    if (priceSource === 'cardkingdom_api_v2' && buylistQtyFlag !== '1') {
      failures.push({
        code: 'META_BUYLIST_FLAG',
        message: `Expected meta.buylist_qty_verified='1' for cardkingdom_api_v2, got "${buylistQtyFlag ?? ''}"`
      });
    } else if (priceSource === 'mtgjson_fallback') {
      if (buylistQtyFlag !== '0') {
        failures.push({
          code: 'META_BUYLIST_FLAG',
          message: `Expected meta.buylist_qty_verified='0' for mtgjson_fallback, got "${buylistQtyFlag ?? ''}"`
        });
      }
      warnings.push(
        'Running in mtgjson_fallback mode: qty_buying is unavailable in AllPricesToday.json; skipping qty_buying-based buylist assertions.'
      );
    }

    // 3. Counts & coverage
    const totalRow = db.prepare('SELECT COUNT(*) AS cnt FROM cards').get() as { cnt: number };
    const totalCards = totalRow.cnt;
    if (totalCards < minCards) {
      failures.push({
        code: 'LOW_CARD_COUNT',
        message: `Expected >= ${minCards} cards, found ${totalCards}`
      });
    }

    const nonPlayableList = Array.from(NON_PLAYABLE_LAYOUTS)
      .map((l) => `'${l}'`)
      .join(', ');

    const coverageRow = db
      .prepare(
        `SELECT
           COUNT(*) AS playable,
           SUM(CASE WHEN price_normal_cents IS NOT NULL OR price_foil_cents IS NOT NULL OR price_etched_cents IS NOT NULL THEN 1 ELSE 0 END) AS priced
         FROM cards
         WHERE layout NOT IN (${nonPlayableList})`
      )
      .get() as { playable: number; priced: number | null };

    const playableCards = coverageRow.playable;
    const pricedPlayableCards = coverageRow.priced ?? 0;
    const coveragePercent =
      playableCards > 0 ? (pricedPlayableCards / playableCards) * 100 : 0;

    if (coveragePercent < minCoveragePercent) {
      failures.push({
        code: 'LOW_PRICE_COVERAGE',
        message: `Playable price coverage ${coveragePercent.toFixed(2)}% is below threshold ${minCoveragePercent}%`
      });
    }

    // 4. Price & compact schema sanity
    const badPriceRow = db
      .prepare(
        `SELECT COUNT(*) AS cnt FROM cards
         WHERE (price_normal_cents IS NOT NULL AND price_normal_cents <= 0)
            OR (price_foil_cents IS NOT NULL AND price_foil_cents <= 0)
            OR (price_etched_cents IS NOT NULL AND price_etched_cents <= 0)
            OR (buylist_normal_cents IS NOT NULL AND buylist_normal_cents <= 0)
            OR (buylist_foil_cents IS NOT NULL AND buylist_foil_cents <= 0)
            OR (buylist_etched_cents IS NOT NULL AND buylist_etched_cents <= 0)`
      )
      .get() as { cnt: number };

    if (badPriceRow.cnt > 0) {
      failures.push({
        code: 'INVALID_PRICE_VALUE',
        message: `Found ${badPriceRow.cnt} rows with non-positive (<= 0) price or buylist cents`
      });
    }

    const badBlobRow = db
      .prepare(
        `SELECT COUNT(*) AS cnt FROM cards
         WHERE scryfall_id IS NULL OR LENGTH(scryfall_id) != 16
            OR art_group_id IS NULL OR art_group_id <= 0`
      )
      .get() as { cnt: number };
    if (badBlobRow.cnt > 0) {
      failures.push({
        code: 'INVALID_COMPACT_KEYS',
        message: `Found ${badBlobRow.cnt} rows with invalid scryfall_id BLOB(16) or art_group_id`
      });
    }

    const badLookupTablesRow = db
      .prepare(
        `SELECT
           (SELECT COUNT(*) FROM sets WHERE code IS NULL OR LENGTH(TRIM(code)) = 0 OR name IS NULL OR LENGTH(TRIM(name)) = 0) AS bad_sets,
           (SELECT COUNT(*) FROM artists WHERE name IS NULL OR LENGTH(TRIM(name)) = 0) AS bad_artists,
           (SELECT COUNT(*) FROM cards c LEFT JOIN sets s ON s.id = c.set_id WHERE s.id IS NULL) AS orphan_sets,
           (SELECT COUNT(*) FROM cards c LEFT JOIN artists a ON a.id = c.artist_id WHERE a.id IS NULL) AS orphan_artists`
      )
      .get() as {
      bad_sets: number;
      bad_artists: number;
      orphan_sets: number;
      orphan_artists: number;
    };

    if (
      badLookupTablesRow.bad_sets > 0 ||
      badLookupTablesRow.bad_artists > 0 ||
      badLookupTablesRow.orphan_sets > 0 ||
      badLookupTablesRow.orphan_artists > 0
    ) {
      failures.push({
        code: 'MISSING_REQUIRED_METADATA',
        message: `Normalized lookup integrity error: ${JSON.stringify(badLookupTablesRow)}`
      });
    }

    const buylistPopRow = db
      .prepare(
        `SELECT COUNT(*) AS cnt FROM cards
         WHERE buylist_normal_cents IS NOT NULL
            OR buylist_foil_cents IS NOT NULL
            OR buylist_etched_cents IS NOT NULL`
      )
      .get() as { cnt: number };
    const buylistPopulatedCount = buylistPopRow.cnt;

    // 5. Golden suite validation (single table scan via IN (...) on BLOB(16), no redundant UNIQUE index needed)
    let expectations: GoldenCardExpectation[] = [];
    if (options.goldenExpectations) {
      expectations = options.goldenExpectations;
    } else if (options.goldenPath) {
      const rawGolden = await readFile(options.goldenPath, 'utf8');
      const json = JSON.parse(rawGolden) as unknown;
      expectations = options.enforceGoldenMinCount === false
        ? (json as GoldenCardExpectation[])
        : GoldenSuiteSchema.parse(json);
    }

    const goldenRowsByUuid = new Map<string, DbCardJoinedRow>();
    if (expectations.length > 0) {
      const blobs = expectations.map((e) => uuidToBytes(e.scryfall_id));
      const placeholders = blobs.map(() => '?').join(', ');
      const rows = db
        .prepare(
          `SELECT c.id, c.scryfall_id, c.art_group_id, c.name,
                  s.code AS set_code, s.name AS set_name,
                  c.collector_number, c.layout, c.is_dfc,
                  c.is_borderless, c.is_retro, c.is_showcase,
                  a.name AS artist, c.default_finish,
                  c.price_normal_cents, c.price_foil_cents, c.price_etched_cents,
                  c.buylist_normal_cents, c.buylist_foil_cents, c.buylist_etched_cents
           FROM cards c
           JOIN sets s ON s.id = c.set_id
           JOIN artists a ON a.id = c.artist_id
           WHERE c.scryfall_id IN (${placeholders})`
        )
        .all(...blobs) as unknown as DbCardJoinedRow[];

      for (const r of rows) {
        goldenRowsByUuid.set(bytesToUuid(r.scryfall_id), r);
      }
    }

    const countArtGroup = db.prepare('SELECT COUNT(*) AS cnt FROM cards WHERE art_group_id = ?');

    let goldenPassed = 0;
    for (const exp of expectations) {
      const row = goldenRowsByUuid.get(exp.scryfall_id.toLowerCase());
      if (!row) {
        failures.push({
          code: 'GOLDEN_MISSING',
          card: exp.label,
          message: `Golden card missing for scryfall_id=${exp.scryfall_id}`
        });
        continue;
      }

      const cardErrors: string[] = [];
      if (row.set_code !== exp.expected_set_code.toUpperCase()) {
        cardErrors.push(`set_code=${row.set_code} expected=${exp.expected_set_code}`);
      }
      if (!row.name.toLowerCase().includes(exp.expected_name_contains.toLowerCase())) {
        cardErrors.push(`name="${row.name}" does not contain "${exp.expected_name_contains}"`);
      }
      if (exp.expected_is_dfc !== undefined && (row.is_dfc === 1) !== exp.expected_is_dfc) {
        cardErrors.push(`is_dfc=${row.is_dfc} expected=${exp.expected_is_dfc ? 1 : 0}`);
      }
      if (
        exp.expected_is_borderless !== undefined &&
        (row.is_borderless === 1) !== exp.expected_is_borderless
      ) {
        cardErrors.push(
          `is_borderless=${row.is_borderless} expected=${exp.expected_is_borderless ? 1 : 0}`
        );
      }
      if (exp.expected_is_retro !== undefined && (row.is_retro === 1) !== exp.expected_is_retro) {
        cardErrors.push(`is_retro=${row.is_retro} expected=${exp.expected_is_retro ? 1 : 0}`);
      }
      if (
        exp.expected_is_showcase !== undefined &&
        (row.is_showcase === 1) !== exp.expected_is_showcase
      ) {
        cardErrors.push(
          `is_showcase=${row.is_showcase} expected=${exp.expected_is_showcase ? 1 : 0}`
        );
      }
      if (
        exp.expected_default_finish !== undefined &&
        row.default_finish !== exp.expected_default_finish
      ) {
        cardErrors.push(
          `default_finish=${row.default_finish} expected=${exp.expected_default_finish}`
        );
      }
      if (
        exp.expected_collector_number !== undefined &&
        row.collector_number !== exp.expected_collector_number
      ) {
        cardErrors.push(
          `collector_number="${row.collector_number}" expected="${exp.expected_collector_number}"`
        );
      }
      if (exp.min_art_group_count !== undefined) {
        const grp = countArtGroup.get(row.art_group_id) as { cnt: number };
        if (grp.cnt < exp.min_art_group_count) {
          cardErrors.push(
            `art_group_count=${grp.cnt} < min=${exp.min_art_group_count} (art_group_id=${row.art_group_id})`
          );
        }
      }
      if (exp.require_retail_price) {
        const hasAny =
          row.price_normal_cents !== null ||
          row.price_foil_cents !== null ||
          row.price_etched_cents !== null;
        if (!hasAny) {
          cardErrors.push('expected at least one retail price (normal/foil/etched)');
        }
      }
      if (exp.require_foil_or_etched_price) {
        if (row.price_foil_cents === null && row.price_etched_cents === null) {
          cardErrors.push('expected foil or etched retail price');
        }
      }
      if (exp.require_no_normal_price && row.price_normal_cents !== null) {
        cardErrors.push(`expected no normal price, got ${row.price_normal_cents}`);
      }

      if (cardErrors.length > 0) {
        failures.push({
          code: 'GOLDEN_ASSERTION',
          card: exp.label,
          message: cardErrors.join('; ')
        });
      } else {
        goldenPassed++;
      }
    }

    // 6. Real micro-benchmark: batch lookup of 9 cards with JOIN sets & JOIN artists (matches mobile app query)
    const sampleIds = db
      .prepare('SELECT id FROM cards ORDER BY id LIMIT 9 OFFSET ?')
      .all(Math.max(0, Math.floor(totalCards / 3))) as Array<{ id: number }>;

    let batchLookupMedianMs = 0;
    let batchLookupP95Ms = 0;
    if (sampleIds.length > 0) {
      const ids = sampleIds.map((r) => r.id);
      const placeholders = ids.map(() => '?').join(', ');
      const batchStmt = db.prepare(
        `SELECT c.id, c.name, s.code AS set_code, s.name AS set_name, a.name AS artist,
                c.art_group_id, c.default_finish,
                c.price_normal_cents, c.price_foil_cents, c.price_etched_cents,
                c.buylist_normal_cents, c.buylist_foil_cents
         FROM cards c
         JOIN sets s ON s.id = c.set_id
         JOIN artists a ON a.id = c.artist_id
         WHERE c.id IN (${placeholders})`
      );
      // Warmup
      batchStmt.all(...ids);

      const timings: number[] = [];
      for (let i = 0; i < 100; i++) {
        const t0 = performance.now();
        batchStmt.all(...ids);
        timings.push(performance.now() - t0);
      }
      timings.sort((a, b) => a - b);
      batchLookupMedianMs = percentile(timings, 50);
      batchLookupP95Ms = percentile(timings, 95);

      if (batchLookupMedianMs > 5) {
        warnings.push(
          `Batch 9-card lookup median latency (${batchLookupMedianMs.toFixed(3)} ms) exceeded 5 ms warning threshold`
        );
      }
    }

    return {
      ok: failures.length === 0,
      priceSource,
      buylistQtyVerified,
      totalCards,
      playableCards,
      pricedPlayableCards,
      coveragePercent,
      buylistPopulatedCount,
      goldenTotal: expectations.length,
      goldenPassed,
      batchLookupMedianMs,
      batchLookupP95Ms,
      failures,
      warnings
    };
  } finally {
    db.close();
  }
}
