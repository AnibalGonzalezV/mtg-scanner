import { readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import {
  ManifestV1Schema,
  type BuildMetadata,
  type ManifestV1
} from '../types.js';
import { gzipFile, sha256File } from '../utils/hash.js';
import type { ReleaseProvider } from './release-provider.js';

export interface PackResult {
  pricesGzPath: string;
  manifestPath: string;
  manifest: ManifestV1;
}

async function readPreviousVectorIndex(
  previousManifestPath: string | null
): Promise<ManifestV1['vector_index']> {
  if (!previousManifestPath) return null;
  try {
    const raw = await readFile(previousManifestPath, 'utf8');
    const parsed = ManifestV1Schema.safeParse(JSON.parse(raw));
    if (parsed.success) {
      return parsed.data.vector_index;
    }
  } catch {
    // Missing or unreadable previous manifest is safe to ignore
  }
  return null;
}

export async function packArtifacts(options: {
  sqlitePath: string;
  idRegistryGzPath: string;
  idRegistryMeta: { sizeBytes: number; sha256: string; entryCount: number };
  distDir: string;
  meta: BuildMetadata;
  versionTag: string;
  releaseProvider: ReleaseProvider;
  previousManifestPath: string | null;
}): Promise<PackResult> {
  const pricesGzPath = join(options.distDir, 'prices.sqlite.gz');
  const manifestPath = join(options.distDir, 'manifest.json');

  const [rawStat, rawSha, gzResult, prevVectorIndex] = await Promise.all([
    stat(options.sqlitePath),
    sha256File(options.sqlitePath),
    gzipFile(options.sqlitePath, pricesGzPath, 9),
    readPreviousVectorIndex(options.previousManifestPath)
  ]);

  const manifest: ManifestV1 = {
    manifest_version: 1,
    min_app_version: '0.1.0',
    generated_at_utc: options.meta.generatedAtUtc,
    price_source: options.meta.priceSource,
    buylist_qty_verified: options.meta.buylistQtyVerified,
    prices_db: {
      version: options.versionTag,
      schema_version: options.meta.schemaVersion,
      url: options.releaseProvider.getAssetUrl('data-latest', 'prices.sqlite.gz'),
      sha256_gz: gzResult.sha256,
      sha256_raw: rawSha,
      size_gz_bytes: gzResult.sizeBytes,
      size_raw_bytes: rawStat.size,
      card_count: options.meta.cardCount
    },
    id_registry: {
      version: options.versionTag,
      url: options.releaseProvider.getAssetUrl('data-latest', 'id_registry.tsv.gz'),
      sha256_gz: options.idRegistryMeta.sha256,
      size_gz_bytes: options.idRegistryMeta.sizeBytes,
      entry_count: options.idRegistryMeta.entryCount
    },
    vector_index: prevVectorIndex
  };

  // Validate against contract before writing
  ManifestV1Schema.parse(manifest);
  await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');

  return { pricesGzPath, manifestPath, manifest };
}
