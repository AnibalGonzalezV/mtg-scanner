import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { afterEach, describe, expect, it } from 'vitest';
import {
  buildBundleFromMtgjson,
  streamMtgjsonUuidToScryfallMap
} from '../src/sources/mtgjson.js';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('mtgjson fallback source', () => {
  it('streams uuid -> scryfallId from AllIdentifiers-like gzipped JSON', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mtg-mj-'));
    tempDirs.push(dir);
    const gzPath = join(dir, 'AllIdentifiers.json.gz');

    const sample = {
      meta: { date: '2026-12-30', version: '5.2.2' },
      data: {
        'aaa-111': {
          name: 'Card A',
          identifiers: {
            scryfallId: '11111111-1111-4111-8111-111111111111',
            cardKingdomId: '100'
          }
        },
        'bbb-222': {
          name: 'Card B {nested}',
          identifiers: {
            scryfallId: '22222222-2222-4222-8222-222222222222'
          }
        }
      }
    };
    await writeFile(gzPath, gzipSync(JSON.stringify(sample)));

    const map = await streamMtgjsonUuidToScryfallMap(gzPath);
    expect(map.size).toBe(2);
    expect(map.get('aaa-111')).toBe('11111111-1111-4111-8111-111111111111');
    expect(map.get('bbb-222')).toBe('22222222-2222-4222-8222-222222222222');
  });

  it('builds PriceBundle with buylistQtyKnown=false and preserves positive buylist', () => {
    const bundle = buildBundleFromMtgjson('11111111-1111-4111-8111-111111111111', {
      retail: {
        normal: { '2026-12-29': 4.5, '2026-12-30': 5.25 },
        foil: { '2026-12-30': 9.99 }
      },
      buylist: {
        normal: { '2026-12-30': 2.1 },
        foil: { '2026-12-30': 0 }
      },
      currency: 'USD'
    });
    expect(bundle).not.toBeNull();
    expect(bundle?.buylistQtyKnown).toBe(false);
    expect(bundle?.normal?.retailCents).toBe(525);
    expect(bundle?.normal?.buylistCents).toBe(210);
    expect(bundle?.foil?.retailCents).toBe(999);
    expect(bundle?.foil?.buylistCents).toBeNull();
  });
});
