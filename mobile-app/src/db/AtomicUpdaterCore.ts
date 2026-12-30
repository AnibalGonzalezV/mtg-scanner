/**
 * Pure platform-agnostic state machine for atomic versioned SQLite & delta index updates.
 * Tested directly under Node.js (`tests/atomic-updater.test.mjs`) to verify rollback safety
 * against corrupt `.part` files, bad SHA-256 hashes, failed PRAGMA quick_check, and low card counts.
 */

export interface ManifestV1Like {
  manifest_version: number;
  generated_at_utc: string;
  price_source: string;
  prices_db: {
    version: string;
    schema_version: number;
    url: string;
    sha256_gz: string;
    sha256_raw: string;
    size_gz_bytes: number;
    size_raw_bytes: number;
    card_count: number;
  };
  vector_index: {
    embedder_model_version: string;
    base: { version: string; url: string; sha256_gz: string; size_gz_bytes: number; vector_count: number } | null;
    delta: { version: string; url: string; sha256_gz: string; size_gz_bytes: number; vector_count: number } | null;
  } | null;
}

export interface ActivePointer {
  pricesFile: string;
  pricesVersion: string;
  pricesSha256Raw: string;
  deltaVersion?: string;
  deltaSha256Gz?: string;
  manifestEtag?: string;
  updatedAtUtc: string;
}

export type UpdateResultStatus =
  | 'skipped_offline'
  | 'up_to_date'
  | 'updated'
  | 'rolled_back';

export interface AtomicUpdateOutcome {
  status: UpdateResultStatus;
  activePointer: ActivePointer | null;
  reason?: string;
  deltaUpdated?: boolean;
}

export interface AtomicUpdaterDeps {
  supportedSchemaVersion: number;
  minCards: number;
  fetchManifest: (etag?: string) => Promise<{ notModified: boolean; etag?: string; manifest?: ManifestV1Like } | null>;
  readPointer: () => Promise<ActivePointer | null>;
  writePointerAtomic: (ptr: ActivePointer) => Promise<void>;
  downloadToPart: (url: string, partName: string) => Promise<void>;
  sha256: (fileName: string) => Promise<string>;
  gunzip: (srcGzName: string, destName: string) => Promise<void>;
  verifySqlite: (fileName: string, expectedSchema: number, minCards: number) => Promise<{ ok: boolean; reason?: string }>;
  hotSwapDb: (newFileName: string) => Promise<void>;
  reloadDeltaIndex: (deltaFileName: string) => Promise<boolean>;
  removeFile: (fileName: string) => Promise<void>;
}

/**
 * Runs the atomic update protocol:
 *   manifest (ETag) -> download .part -> SHA-256 gz -> gunzip -> SHA-256 raw
 *   -> temp PRAGMA quick_check + schema_version + COUNT(*) > minCards
 *   -> hot-swap DB handle -> atomic pointer write -> cleanup old file.
 * Any failure deletes staging artifacts and leaves active DB & pointer completely untouched.
 */
export async function runAtomicUpdate(deps: AtomicUpdaterDeps): Promise<AtomicUpdateOutcome> {
  const prevPointer = await deps.readPointer();

  let manifestResp: { notModified: boolean; etag?: string; manifest?: ManifestV1Like } | null = null;
  try {
    manifestResp = await deps.fetchManifest(prevPointer?.manifestEtag);
  } catch (err) {
    return { status: 'skipped_offline', activePointer: prevPointer, reason: (err as Error).message };
  }

  if (!manifestResp) {
    return { status: 'skipped_offline', activePointer: prevPointer, reason: 'No manifest configured or unreachable' };
  }
  if (manifestResp.notModified || !manifestResp.manifest) {
    return { status: 'up_to_date', activePointer: prevPointer };
  }

  const manifest = manifestResp.manifest;
  const dbInfo = manifest.prices_db;
  const needDbUpdate =
    !prevPointer ||
    prevPointer.pricesSha256Raw !== dbInfo.sha256_raw;

  const deltaInfo = manifest.vector_index?.delta ?? null;
  const needDeltaUpdate =
    Boolean(deltaInfo) &&
    prevPointer?.deltaSha256Gz !== deltaInfo?.sha256_gz;

  if (!needDbUpdate && !needDeltaUpdate) {
    return { status: 'up_to_date', activePointer: prevPointer };
  }

  let nextPointer: ActivePointer = prevPointer
    ? { ...prevPointer }
    : {
        pricesFile: 'prices.sqlite',
        pricesVersion: 'local',
        pricesSha256Raw: '',
        updatedAtUtc: new Date().toISOString()
      };
  const oldPricesFile = prevPointer?.pricesFile;

  // --- 1. Atomic prices.sqlite update ---
  if (needDbUpdate) {
    const partGz = `prices_${dbInfo.version}.sqlite.gz.part`;
    const tmpRaw = `prices_${dbInfo.version}.sqlite`;
    try {
      await deps.downloadToPart(dbInfo.url, partGz);
      const gzHash = await deps.sha256(partGz);
      if (gzHash !== dbInfo.sha256_gz) {
        throw new Error(`gz SHA-256 mismatch: got=${gzHash} expected=${dbInfo.sha256_gz}`);
      }

      await deps.gunzip(partGz, tmpRaw);
      await deps.removeFile(partGz);

      const rawHash = await deps.sha256(tmpRaw);
      if (rawHash !== dbInfo.sha256_raw) {
        throw new Error(`raw SHA-256 mismatch: got=${rawHash} expected=${dbInfo.sha256_raw}`);
      }

      const verification = await deps.verifySqlite(
        tmpRaw,
        deps.supportedSchemaVersion,
        deps.minCards
      );
      if (!verification.ok) {
        throw new Error(`SQLite candidate verification failed: ${verification.reason ?? 'unknown'}`);
      }

      // Hot-swap open handle before flipping active_db.json
      await deps.hotSwapDb(tmpRaw);

      nextPointer = {
        ...nextPointer,
        pricesFile: tmpRaw,
        pricesVersion: dbInfo.version,
        pricesSha256Raw: rawHash,
        manifestEtag: manifestResp.etag,
        updatedAtUtc: new Date().toISOString()
      };
      await deps.writePointerAtomic(nextPointer);

      // Safe cleanup of obsolete previous versioned DB
      if (oldPricesFile && oldPricesFile !== tmpRaw && oldPricesFile !== 'prices.sqlite') {
        await deps.removeFile(oldPricesFile);
      }
    } catch (err) {
      await deps.removeFile(partGz).catch(() => undefined);
      await deps.removeFile(tmpRaw).catch(() => undefined);
      return {
        status: 'rolled_back',
        activePointer: prevPointer,
        reason: (err as Error).message
      };
    }
  }

  // --- 2. Atomic catalog_delta.usearch update ---
  let deltaUpdated = false;
  if (needDeltaUpdate && deltaInfo) {
    const deltaPartGz = `catalog_delta_${deltaInfo.version}.usearch.gz.part`;
    const deltaRaw = `catalog_delta_${deltaInfo.version}.usearch`;
    try {
      await deps.downloadToPart(deltaInfo.url, deltaPartGz);
      const dHash = await deps.sha256(deltaPartGz);
      if (dHash !== deltaInfo.sha256_gz) {
        throw new Error(`delta gz SHA-256 mismatch: got=${dHash} expected=${deltaInfo.sha256_gz}`);
      }
      await deps.gunzip(deltaPartGz, deltaRaw);
      await deps.removeFile(deltaPartGz);

      const reloaded = await deps.reloadDeltaIndex(deltaRaw);
      if (!reloaded) {
        throw new Error('VectorStore refused new delta index mmap');
      }

      nextPointer = {
        ...nextPointer,
        deltaVersion: deltaInfo.version,
        deltaSha256Gz: dHash,
        manifestEtag: manifestResp.etag,
        updatedAtUtc: new Date().toISOString()
      };
      await deps.writePointerAtomic(nextPointer);
      deltaUpdated = true;
    } catch {
      await deps.removeFile(deltaPartGz).catch(() => undefined);
      await deps.removeFile(deltaRaw).catch(() => undefined);
      // Keep active DB update intact if only delta failed
    }
  }

  return {
    status: 'updated',
    activePointer: nextPointer,
    deltaUpdated
  };
}
