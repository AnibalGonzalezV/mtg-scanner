import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  assignStableIds,
  createEmptyRegistry,
  loadIdRegistryFromGz,
  saveIdRegistryGz
} from '../src/registry/id-registry.js';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('id-registry', () => {
  it('preserves existing IDs immutably and assigns deterministic IDs to new cards', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mtg-reg-'));
    tempDirs.push(dir);
    const gzPath = join(dir, 'id_registry.tsv.gz');

    const reg = createEmptyRegistry();
    const firstBatch = [
      { id: 'bbbbbbbb-0000-4000-8000-000000000002', released_at: '2024-06-01', set: 'mh3', collector_number: '2' },
      { id: 'aaaaaaaa-0000-4000-8000-000000000001', released_at: '1993-08-05', set: 'lea', collector_number: '1' }
    ];
    const r1 = assignStableIds(reg, firstBatch);
    expect(r1.addedCount).toBe(2);
    expect(r1.preservedCount).toBe(0);
    // Earlier released_at gets lower id
    expect(r1.assignedMap.get('aaaaaaaa-0000-4000-8000-000000000001')).toBe(1);
    expect(r1.assignedMap.get('bbbbbbbb-0000-4000-8000-000000000002')).toBe(2);

    await saveIdRegistryGz(reg, gzPath);
    const reloaded = await loadIdRegistryFromGz(gzPath);
    expect(reloaded.scryfallToId.size).toBe(2);
    expect(reloaded.nextId).toBe(3);

    const secondBatch = [
      { id: 'cccccccc-0000-4000-8000-000000000003', released_at: '1994-01-01', set: 'leg', collector_number: '1' },
      { id: 'bbbbbbbb-0000-4000-8000-000000000002', released_at: '2024-06-01', set: 'mh3', collector_number: '2' }
    ];
    const r2 = assignStableIds(reloaded, secondBatch);
    expect(r2.preservedCount).toBe(1);
    expect(r2.addedCount).toBe(1);
    expect(r2.assignedMap.get('bbbbbbbb-0000-4000-8000-000000000002')).toBe(2);
    expect(r2.assignedMap.get('cccccccc-0000-4000-8000-000000000003')).toBe(3);
  });
});
