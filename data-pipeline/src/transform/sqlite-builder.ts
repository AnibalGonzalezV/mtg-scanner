import { mkdir, rename, unlink } from 'node:fs/promises';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { BuildMetadata, NormalizedCardRow } from '../types.js';
import { uuidToBytes } from '../utils/uuid.js';

export const SCHEMA_VERSION = 1;

export const SCHEMA_DDL = `
CREATE TABLE meta (
  key   TEXT PRIMARY KEY NOT NULL,
  value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE sets (
  id    INTEGER PRIMARY KEY,
  code  TEXT NOT NULL UNIQUE,
  name  TEXT NOT NULL
);

CREATE TABLE artists (
  id    INTEGER PRIMARY KEY,
  name  TEXT NOT NULL UNIQUE
);

CREATE TABLE cards (
  id                    INTEGER PRIMARY KEY,
  scryfall_id           BLOB NOT NULL,
  oracle_id             INTEGER,
  art_group_id          INTEGER NOT NULL,
  name                  TEXT NOT NULL,
  set_id                INTEGER NOT NULL REFERENCES sets(id),
  collector_number      TEXT NOT NULL,
  rarity                TEXT NOT NULL,
  layout                TEXT NOT NULL,
  is_dfc                INTEGER NOT NULL DEFAULT 0,
  frame_version         TEXT NOT NULL,
  is_borderless         INTEGER NOT NULL DEFAULT 0,
  is_retro              INTEGER NOT NULL DEFAULT 0,
  is_showcase           INTEGER NOT NULL DEFAULT 0,
  artist_id             INTEGER NOT NULL REFERENCES artists(id),
  default_finish        TEXT NOT NULL DEFAULT 'normal',
  price_normal_cents    INTEGER,
  price_foil_cents      INTEGER,
  price_etched_cents    INTEGER,
  buylist_normal_cents  INTEGER,
  buylist_foil_cents    INTEGER,
  buylist_etched_cents  INTEGER,
  updated_at            INTEGER NOT NULL
);

CREATE INDEX idx_cards_art_group
  ON cards (art_group_id, COALESCE(price_normal_cents, price_foil_cents, price_etched_cents, 0) DESC);

CREATE INDEX idx_cards_set_collector
  ON cards (set_id, collector_number);
`;

function buildSortedStringIdMap(values: Iterable<string>): {
  map: Map<string, number>;
  ordered: string[];
} {
  const unique = Array.from(new Set(values)).sort((a, b) => a.localeCompare(b));
  const map = new Map<string, number>();
  for (let i = 0; i < unique.length; i++) {
    map.set(unique[i]!, i + 1);
  }
  return { map, ordered: unique };
}

export async function buildPricesSqlite(
  destPath: string,
  rows: ReadonlyArray<NormalizedCardRow>,
  meta: BuildMetadata
): Promise<void> {
  // Guarantee scryfall_id uniqueness in memory since the read-only mobile DB omits a redundant UNIQUE index
  const seenScryfallIds = new Set<string>();
  const setNamesByCode = new Map<string, string>();
  const artistNames = new Set<string>();
  const artGroupUuids = new Set<string>();
  const oracleUuids = new Set<string>();

  for (const r of rows) {
    const sid = r.scryfall_id.toLowerCase();
    if (seenScryfallIds.has(sid)) {
      throw new Error(`Duplicate scryfall_id detected before SQLite build: ${sid}`);
    }
    seenScryfallIds.add(sid);

    if (!setNamesByCode.has(r.set_code)) {
      setNamesByCode.set(r.set_code, r.set_name);
    }
    artistNames.add(r.artist);
    artGroupUuids.add(r.art_group_id);
    if (r.oracle_id !== null && r.oracle_id.length > 0) {
      oracleUuids.add(r.oracle_id);
    }
  }

  const { map: setCodeToId, ordered: orderedSetCodes } = buildSortedStringIdMap(setNamesByCode.keys());
  const { map: artistNameToId, ordered: orderedArtists } = buildSortedStringIdMap(artistNames);
  const { map: artGroupToInt } = buildSortedStringIdMap(artGroupUuids);
  const { map: oracleToInt } = buildSortedStringIdMap(oracleUuids);

  await mkdir(dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.tmp`;
  await unlink(tmpPath).catch(() => undefined);

  const db = new DatabaseSync(tmpPath);
  try {
    db.exec('PRAGMA page_size = 4096;');
    db.exec('PRAGMA journal_mode = OFF;');
    db.exec('PRAGMA synchronous = OFF;');
    db.exec(SCHEMA_DDL);

    const insertMeta = db.prepare('INSERT INTO meta (key, value) VALUES (?, ?)');
    const insertSet = db.prepare('INSERT INTO sets (id, code, name) VALUES (?, ?, ?)');
    const insertArtist = db.prepare('INSERT INTO artists (id, name) VALUES (?, ?)');
    const insertCard = db.prepare(`
      INSERT INTO cards (
        id, scryfall_id, oracle_id, art_group_id, name, set_id,
        collector_number, rarity, layout, is_dfc, frame_version,
        is_borderless, is_retro, is_showcase, artist_id, default_finish,
        price_normal_cents, price_foil_cents, price_etched_cents,
        buylist_normal_cents, buylist_foil_cents, buylist_etched_cents,
        updated_at
      ) VALUES (
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?,
        ?, ?, ?,
        ?
      )
    `);

    db.exec('BEGIN IMMEDIATE;');
    try {
      const metaEntries: Array<[string, string]> = [
        ['schema_version', String(meta.schemaVersion)],
        ['generated_at_utc', meta.generatedAtUtc],
        ['price_source', meta.priceSource],
        ['buylist_qty_verified', meta.buylistQtyVerified ? '1' : '0'],
        ['scryfall_bulk_updated_at', meta.scryfallBulkUpdatedAt],
        ['ck_created_at', meta.ckCreatedAt ?? ''],
        ['catalog_cutoff_date', meta.catalogCutoffDate ?? ''],
        ['card_count', String(meta.cardCount)],
        ['set_count', String(orderedSetCodes.length)],
        ['artist_count', String(orderedArtists.length)],
        ['art_group_count', String(artGroupToInt.size)]
      ];
      for (const [k, v] of metaEntries) {
        insertMeta.run(k, v);
      }

      for (let i = 0; i < orderedSetCodes.length; i++) {
        const code = orderedSetCodes[i]!;
        insertSet.run(i + 1, code, setNamesByCode.get(code)!);
      }

      for (let i = 0; i < orderedArtists.length; i++) {
        insertArtist.run(i + 1, orderedArtists[i]!);
      }

      for (const r of rows) {
        const setId = setCodeToId.get(r.set_code)!;
        const artistId = artistNameToId.get(r.artist)!;
        const artGroupInt = artGroupToInt.get(r.art_group_id)!;
        const oracleInt =
          r.oracle_id !== null && r.oracle_id.length > 0
            ? (oracleToInt.get(r.oracle_id) ?? null)
            : null;

        insertCard.run(
          r.id,
          uuidToBytes(r.scryfall_id),
          oracleInt,
          artGroupInt,
          r.name,
          setId,
          r.collector_number,
          r.rarity,
          r.layout,
          r.is_dfc,
          r.frame_version,
          r.is_borderless,
          r.is_retro,
          r.is_showcase,
          artistId,
          r.default_finish,
          r.price_normal_cents,
          r.price_foil_cents,
          r.price_etched_cents,
          r.buylist_normal_cents,
          r.buylist_foil_cents,
          r.buylist_etched_cents,
          r.updated_at
        );
      }

      db.exec('COMMIT;');
    } catch (err) {
      db.exec('ROLLBACK;');
      throw err;
    }

    db.exec('ANALYZE;');
    db.exec('PRAGMA journal_mode = DELETE;');
    db.exec('VACUUM;');
  } finally {
    db.close();
  }

  await rename(tmpPath, destPath);
}
