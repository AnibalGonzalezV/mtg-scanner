import { createReadStream, createWriteStream } from 'node:fs';
import { access, mkdir, rename, stat, unlink } from 'node:fs/promises';
import { dirname } from 'node:path';
import readline from 'node:readline';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { createGunzip, createGzip } from 'node:zlib';
import type { ScryfallCardRaw } from '../types.js';
import { sha256File } from '../utils/hash.js';
import { downloadToFile, HttpStatusError } from '../utils/http.js';

export const ID_REGISTRY_HEADER = 'id\tscryfall_id';

export interface IdRegistry {
  scryfallToId: Map<string, number>;
  idToScryfall: Map<number, string>;
  nextId: number;
  initialCount: number;
}

export function createEmptyRegistry(): IdRegistry {
  return {
    scryfallToId: new Map(),
    idToScryfall: new Map(),
    nextId: 1,
    initialCount: 0
  };
}

export async function loadIdRegistryFromGz(gzPath: string): Promise<IdRegistry> {
  const registry = createEmptyRegistry();
  const input = createReadStream(gzPath).pipe(createGunzip());
  const rl = readline.createInterface({ input, crlfDelay: Infinity });

  let lineNo = 0;
  for await (const rawLine of rl) {
    lineNo++;
    const line = rawLine.trim();
    if (line.length === 0) continue;
    if (lineNo === 1 && line === ID_REGISTRY_HEADER) continue;

    const parts = line.split('\t');
    if (parts.length !== 2) {
      throw new Error(`Invalid id_registry format at line ${lineNo}: "${line}"`);
    }
    const idStr = parts[0]!;
    const scryfallId = parts[1]!.toLowerCase();
    const id = Number.parseInt(idStr, 10);
    if (!Number.isSafeInteger(id) || id <= 0) {
      throw new Error(`Invalid numeric ID at line ${lineNo}: "${idStr}"`);
    }
    if (registry.idToScryfall.has(id)) {
      throw new Error(`Duplicate ID ${id} in id_registry at line ${lineNo}`);
    }
    if (registry.scryfallToId.has(scryfallId)) {
      throw new Error(`Duplicate scryfall_id ${scryfallId} in id_registry at line ${lineNo}`);
    }
    registry.scryfallToId.set(scryfallId, id);
    registry.idToScryfall.set(id, scryfallId);
    if (id >= registry.nextId) {
      registry.nextId = id + 1;
    }
  }

  registry.initialCount = registry.scryfallToId.size;
  return registry;
}

/**
 * Loads id_registry.tsv.gz from localPath if present, otherwise attempts to fetch
 * it from releaseUrl (GitHub Releases `data-latest`). Never stored in Git history.
 */
export async function loadOrFetchIdRegistry(options: {
  localPath: string;
  releaseUrl: string | null;
  useCache: boolean;
}): Promise<{ registry: IdRegistry; source: 'local' | 'release' | 'bootstrap' }> {
  try {
    await access(options.localPath);
    const registry = await loadIdRegistryFromGz(options.localPath);
    console.log(
      `[registry] loaded ${registry.scryfallToId.size} stable IDs from local ${options.localPath}`
    );
    return { registry, source: 'local' };
  } catch {
    // Not present locally
  }

  if (options.releaseUrl) {
    try {
      await downloadToFile(options.releaseUrl, options.localPath, {
        useCache: options.useCache,
        headers: { Accept: 'application/octet-stream' }
      });
      const registry = await loadIdRegistryFromGz(options.localPath);
      console.log(
        `[registry] downloaded ${registry.scryfallToId.size} stable IDs from ${options.releaseUrl}`
      );
      return { registry, source: 'release' };
    } catch (err) {
      if (err instanceof HttpStatusError && err.status === 404) {
        console.warn(
          `[registry] ${options.releaseUrl} returned 404 — bootstrapping a new registry from scratch`
        );
        return { registry: createEmptyRegistry(), source: 'bootstrap' };
      }
      throw err;
    }
  }

  console.warn('[registry] no local registry or release URL provided — bootstrapping from scratch');
  return { registry: createEmptyRegistry(), source: 'bootstrap' };
}

/**
 * Assigns immutable monotonically increasing uint32 IDs to new Scryfall IDs.
 * Existing mappings are NEVER modified or reused (protecting USearch keys = id << 1 | face).
 */
export function assignStableIds(
  registry: IdRegistry,
  cards: ReadonlyArray<Pick<ScryfallCardRaw, 'id' | 'released_at' | 'set' | 'collector_number'>>
): { assignedMap: Map<string, number>; addedCount: number; preservedCount: number } {
  const assignedMap = new Map<string, number>();
  const newCards: Array<Pick<ScryfallCardRaw, 'id' | 'released_at' | 'set' | 'collector_number'>> = [];
  const seen = new Set<string>();
  let preservedCount = 0;

  for (const card of cards) {
    const key = card.id.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);

    const existing = registry.scryfallToId.get(key);
    if (existing !== undefined) {
      assignedMap.set(key, existing);
      preservedCount++;
    } else {
      newCards.push(card);
    }
  }

  // Deterministic ordering for newly discovered cards
  newCards.sort((a, b) => {
    const ra = a.released_at ?? '9999-99-99';
    const rb = b.released_at ?? '9999-99-99';
    if (ra !== rb) return ra.localeCompare(rb);
    const sa = a.set.localeCompare(b.set);
    if (sa !== 0) return sa;
    const ca = a.collector_number.localeCompare(b.collector_number);
    if (ca !== 0) return ca;
    return a.id.localeCompare(b.id);
  });

  let addedCount = 0;
  for (const card of newCards) {
    const key = card.id.toLowerCase();
    const id = registry.nextId++;
    if (id > 0x7fffffff) {
      throw new Error('ID registry exceeded uint31 limit safe for (id << 1 | face) USearch key');
    }
    registry.scryfallToId.set(key, id);
    registry.idToScryfall.set(id, key);
    assignedMap.set(key, id);
    addedCount++;
  }

  return { assignedMap, addedCount, preservedCount };
}

export async function saveIdRegistryGz(
  registry: IdRegistry,
  destGzPath: string
): Promise<{ sizeBytes: number; sha256: string; entryCount: number }> {
  await mkdir(dirname(destGzPath), { recursive: true });
  const partPath = `${destGzPath}.part`;

  const sortedIds = Array.from(registry.idToScryfall.keys()).sort((a, b) => a - b);

  async function* generateLines(): AsyncGenerator<string> {
    yield `${ID_REGISTRY_HEADER}\n`;
    for (const id of sortedIds) {
      yield `${id}\t${registry.idToScryfall.get(id)!}\n`;
    }
  }

  try {
    await pipeline(
      Readable.from(generateLines()),
      createGzip({ level: 9 }),
      createWriteStream(partPath)
    );
    await rename(partPath, destGzPath);
    const [info, sha256] = await Promise.all([stat(destGzPath), sha256File(destGzPath)]);
    return { sizeBytes: info.size, sha256, entryCount: sortedIds.length };
  } catch (err) {
    await unlink(partPath).catch(() => undefined);
    throw err;
  }
}
