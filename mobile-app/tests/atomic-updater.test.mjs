import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { runAtomicUpdate } from '../src/db/AtomicUpdaterCore.ts';

function makeManifest(overrides = {}) {
  return {
    manifest_version: 1,
    generated_at_utc: '2026-12-30T06:00:00Z',
    price_source: 'cardkingdom_api_v2',
    prices_db: {
      version: '2026-12-30',
      schema_version: 1,
      url: 'https://example.com/prices.sqlite.gz',
      sha256_gz: 'good_gz_hash',
      sha256_raw: 'good_raw_hash',
      size_gz_bytes: 1000,
      size_raw_bytes: 2000,
      card_count: 111154
    },
    vector_index: {
      embedder_model_version: 'mobilenetv3_l075_160x224_i8_v1',
      base: null,
      delta: {
        version: '2026-12-30',
        url: 'https://example.com/catalog_delta.usearch.gz',
        sha256_gz: 'good_delta_hash',
        size_gz_bytes: 500,
        vector_count: 50
      }
    },
    ...overrides
  };
}

function makeFakeEnv(prevPointer = {
  pricesFile: 'prices_2026-12-29.sqlite',
  pricesVersion: '2026-12-29',
  pricesSha256Raw: 'old_raw_hash',
  updatedAtUtc: '2026-12-29T06:00:00Z'
}) {
  const events = [];
  const removed = [];
  let pointer = prevPointer;
  let swappedTo = null;
  let deltaReloaded = null;

  const deps = {
    supportedSchemaVersion: 1,
    minCards: 80000,
    fetchManifest: async () => ({ notModified: false, etag: '"v2"', manifest: makeManifest() }),
    readPointer: async () => pointer,
    writePointerAtomic: async (p) => {
      events.push('writePointer');
      pointer = p;
    },
    downloadToPart: async (_u, part) => {
      events.push(`download:${part}`);
    },
    sha256: async (name) => {
      if (name.includes('delta')) return 'good_delta_hash';
      return name.endsWith('.gz.part') ? 'good_gz_hash' : 'good_raw_hash';
    },
    gunzip: async (src, dst) => {
      events.push(`gunzip:${src}->${dst}`);
    },
    verifySqlite: async () => ({ ok: true }),
    hotSwapDb: async (f) => {
      events.push(`hotSwap:${f}`);
      swappedTo = f;
    },
    reloadDeltaIndex: async (f) => {
      events.push(`reloadDelta:${f}`);
      deltaReloaded = f;
      return true;
    },
    removeFile: async (f) => {
      removed.push(f);
    }
  };

  return {
    deps,
    events,
    removed,
    getPointer: () => pointer,
    getSwappedTo: () => swappedTo,
    getDeltaReloaded: () => deltaReloaded
  };
}

describe('AtomicUpdaterCore resilience', () => {
  it('skips cleanly when offline or no manifest URL configured', async () => {
    const env = makeFakeEnv();
    env.deps.fetchManifest = async () => null;
    const res = await runAtomicUpdate(env.deps);
    assert.equal(res.status, 'skipped_offline');
    assert.equal(env.getPointer().pricesFile, 'prices_2026-12-29.sqlite');
    assert.equal(env.getSwappedTo(), null);
  });

  it('rolls back cleanly on corrupt .part (gz SHA-256 mismatch) without touching active DB', async () => {
    const env = makeFakeEnv();
    env.deps.sha256 = async (name) => (name.endsWith('.gz.part') ? 'corrupt_hash' : 'good_raw_hash');
    const res = await runAtomicUpdate(env.deps);
    assert.equal(res.status, 'rolled_back');
    assert.equal(env.getSwappedTo(), null);
    assert.equal(env.getPointer().pricesFile, 'prices_2026-12-29.sqlite');
    assert.ok(env.removed.includes('prices_2026-12-30.sqlite.gz.part'));
  });

  it('rolls back cleanly when candidate SQLite fails PRAGMA quick_check / minCards', async () => {
    const env = makeFakeEnv();
    env.deps.verifySqlite = async () => ({ ok: false, reason: 'Card count 120 <= 80000' });
    const res = await runAtomicUpdate(env.deps);
    assert.equal(res.status, 'rolled_back');
    assert.equal(env.getSwappedTo(), null);
    assert.equal(env.getPointer().pricesFile, 'prices_2026-12-29.sqlite');
    assert.ok(env.removed.includes('prices_2026-12-30.sqlite'));
  });

  it('hot-swaps DB, updates pointer atomically, removes obsolete file, and reloads delta on success', async () => {
    const env = makeFakeEnv();
    const res = await runAtomicUpdate(env.deps);
    assert.equal(res.status, 'updated');
    assert.equal(res.deltaUpdated, true);
    assert.equal(env.getSwappedTo(), 'prices_2026-12-30.sqlite');
    assert.equal(env.getDeltaReloaded(), 'catalog_delta_2026-12-30.usearch');
    assert.equal(env.getPointer().pricesFile, 'prices_2026-12-30.sqlite');
    assert.equal(env.getPointer().manifestEtag, '"v2"');
    assert.ok(env.removed.includes('prices_2026-12-29.sqlite'));
  });

  it('returns up_to_date on HTTP 304 Not Modified', async () => {
    const env = makeFakeEnv();
    env.deps.fetchManifest = async () => ({ notModified: true, etag: '"v1"' });
    const res = await runAtomicUpdate(env.deps);
    assert.equal(res.status, 'up_to_date');
  });
});
