import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { packArtifacts } from './publish/packer.js';
import { createReleaseProvider } from './publish/release-provider.js';
import {
  assignStableIds,
  loadOrFetchIdRegistry,
  saveIdRegistryGz
} from './registry/id-registry.js';
import { fetchCardKingdomPrices } from './sources/cardkingdom.js';
import { fetchMtgjsonFallbackPrices } from './sources/mtgjson.js';
import {
  downloadScryfallDefaultCards,
  streamScryfallPaperCards
} from './sources/scryfall.js';
import { normalizeCard } from './transform/normalizer.js';
import { buildPricesSqlite, SCHEMA_VERSION } from './transform/sqlite-builder.js';
import type {
  BuildMetadata,
  NormalizedCardRow,
  PipelineOptions,
  PriceBundle,
  PriceSource,
  ScryfallCardRaw
} from './types.js';
import { validatePricesDatabase } from './validate/validator.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const PIPELINE_ROOT = resolve(__dirname, '..');

function parseArgs(argv: string[]): PipelineOptions {
  const getFlagValue = (flag: string): string | null => {
    const idx = argv.indexOf(flag);
    if (idx === -1 || idx + 1 >= argv.length) return null;
    return argv[idx + 1] ?? null;
  };

  const defaultRepoBase =
    process.env.GITHUB_REPOSITORY !== undefined
      ? `https://github.com/${process.env.GITHUB_REPOSITORY}`
      : 'https://github.com/OWNER/mtg-scanner';

  const releaseBaseUrl = getFlagValue('--release-base-url') ?? defaultRepoBase;

  return {
    useCache: argv.includes('--use-cache'),
    forceMtgjson: argv.includes('--force-mtgjson'),
    skipDownload: argv.includes('--skip-download'),
    validateOnly: argv.includes('--validate-only'),
    tmpDir: resolve(getFlagValue('--tmp-dir') ?? join(PIPELINE_ROOT, 'tmp')),
    distDir: resolve(getFlagValue('--dist-dir') ?? join(PIPELINE_ROOT, 'dist')),
    registryUrl:
      getFlagValue('--registry-url') ??
      `${releaseBaseUrl.replace(/\/+$/, '')}/releases/download/data-latest/id_registry.tsv.gz`,
    releaseBaseUrl,
    goldenPath: resolve(
      getFlagValue('--golden-path') ?? join(PIPELINE_ROOT, 'src', 'validate', 'golden-cards.json')
    ),
    previousManifestPath: getFlagValue('--prev-manifest'),
    minCards: Number.parseInt(getFlagValue('--min-cards') ?? '80000', 10),
    minCoveragePercent: Number.parseFloat(getFlagValue('--min-coverage') ?? '94')
  };
}

function formatDateTag(date: Date): string {
  return date.toISOString().slice(0, 10);
}

async function run(): Promise<void> {
  const tStart = Date.now();
  const options = parseArgs(process.argv.slice(2));
  const releaseProvider = createReleaseProvider(options.releaseBaseUrl);

  await mkdir(options.tmpDir, { recursive: true });
  await mkdir(options.distDir, { recursive: true });

  const sqlitePath = join(options.distDir, 'prices.sqlite');
  const idRegistryOutPath = join(options.distDir, 'id_registry.tsv.gz');
  const idRegistryInputPath = join(options.tmpDir, 'id_registry.tsv.gz');

  if (options.validateOnly) {
    console.log(`[cli] validate-only mode against ${sqlitePath}`);
    const report = await validatePricesDatabase({
      sqlitePath,
      goldenPath: options.goldenPath,
      minCards: options.minCards,
      minCoveragePercent: options.minCoveragePercent
    });
    console.log(JSON.stringify(report, null, 2));
    if (!report.ok) {
      process.exitCode = 1;
    }
    return;
  }

  // 1. Load or fetch id_registry.tsv.gz from GitHub Releases (never stored in Git)
  const { registry, source: registrySource } = await loadOrFetchIdRegistry({
    localPath: idRegistryInputPath,
    releaseUrl: options.skipDownload ? null : options.registryUrl,
    useCache: options.useCache
  });
  console.log(`[cli] id_registry source=${registrySource}, initial_count=${registry.initialCount}`);

  // 2. Download & stream Scryfall default_cards (.jsonl.gz)
  const scryfallAsset = await downloadScryfallDefaultCards({
    tmpDir: options.tmpDir,
    useCache: options.useCache,
    skipDownload: options.skipDownload
  });

  const scryfallCards: ScryfallCardRaw[] = [];
  const scryfallStats = await streamScryfallPaperCards(
    scryfallAsset.filePath,
    scryfallAsset.format,
    (card) => {
      scryfallCards.push(card);
    }
  );
  console.log(
    `[scryfall] streamed ${scryfallStats.totalRead} -> kept ${scryfallStats.totalKept} paper cards ` +
      `(digital=${scryfallStats.skippedDigital}, non_paper=${scryfallStats.skippedNonPaper})`
  );

  // 3. Assign immutable stable IDs
  const { assignedMap, addedCount, preservedCount } = assignStableIds(registry, scryfallCards);
  console.log(`[registry] preserved=${preservedCount}, newly_assigned=${addedCount}, total=${registry.scryfallToId.size}`);

  // 4. Fetch prices (Card Kingdom API v2 primary, MTGJSON circuit-breaker fallback)
  let priceSource: PriceSource = 'cardkingdom_api_v2';
  let buylistQtyVerified = true;
  let ckCreatedAt: string | null = null;
  let pricesByScryfallId = new Map<string, PriceBundle>();

  if (!options.forceMtgjson) {
    try {
      const ckResult = await fetchCardKingdomPrices({
        tmpDir: options.tmpDir,
        useCache: options.useCache,
        skipDownload: options.skipDownload
      });
      pricesByScryfallId = ckResult.pricesByScryfallId;
      ckCreatedAt = ckResult.ckCreatedAt;
      priceSource = 'cardkingdom_api_v2';
      buylistQtyVerified = true;
    } catch (err) {
      console.error(
        `[cli] Card Kingdom API v2 failed (${(err as Error).message}); activating MTGJSON fallback...`
      );
      const fb = await fetchMtgjsonFallbackPrices({
        tmpDir: options.tmpDir,
        useCache: options.useCache,
        skipDownload: options.skipDownload
      });
      pricesByScryfallId = fb.pricesByScryfallId;
      ckCreatedAt = fb.date;
      priceSource = 'mtgjson_fallback';
      buylistQtyVerified = false;
    }
  } else {
    console.log('[cli] --force-mtgjson enabled; using MTGJSON fallback source');
    const fb = await fetchMtgjsonFallbackPrices({
      tmpDir: options.tmpDir,
      useCache: options.useCache,
      skipDownload: options.skipDownload
    });
    pricesByScryfallId = fb.pricesByScryfallId;
    ckCreatedAt = fb.date;
    priceSource = 'mtgjson_fallback';
    buylistQtyVerified = false;
  }

  // 5. Normalize & deduplicate by scryfall_id
  const now = new Date();
  const updatedAtEpoch = Math.floor(now.getTime() / 1000);
  const rows: NormalizedCardRow[] = [];
  const seenIds = new Set<string>();

  for (const card of scryfallCards) {
    const key = card.id.toLowerCase();
    if (seenIds.has(key)) continue;
    seenIds.add(key);

    const stableId = assignedMap.get(key);
    if (stableId === undefined) {
      throw new Error(`Missing stable ID assignment for scryfall_id=${key}`);
    }
    const priceBundle = pricesByScryfallId.get(key) ?? null;
    rows.push(normalizeCard(card, stableId, priceBundle, priceSource, updatedAtEpoch));
  }

  // 6. Build SQLite database via native node:sqlite
  const meta: BuildMetadata = {
    schemaVersion: SCHEMA_VERSION,
    generatedAtUtc: now.toISOString(),
    priceSource,
    buylistQtyVerified,
    scryfallBulkUpdatedAt: scryfallAsset.updatedAt,
    ckCreatedAt,
    catalogCutoffDate: null,
    cardCount: rows.length
  };
  await buildPricesSqlite(sqlitePath, rows, meta);
  console.log(`[sqlite] built ${sqlitePath} (${rows.length} rows)`);

  // 7. Persist updated id_registry.tsv.gz to dist/ (uploaded to GitHub Releases)
  const idRegistryMeta = await saveIdRegistryGz(registry, idRegistryOutPath);
  console.log(
    `[registry] saved ${idRegistryOutPath} (${idRegistryMeta.entryCount} entries, ${(idRegistryMeta.sizeBytes / (1024 * 1024)).toFixed(2)} MB)`
  );

  // 8. Validate database, Golden Suite & 9-card lookup micro-benchmark
  const report = await validatePricesDatabase({
    sqlitePath,
    goldenPath: options.goldenPath,
    minCards: options.minCards,
    minCoveragePercent: options.minCoveragePercent
  });
  await writeFile(
    join(options.distDir, 'validation-report.json'),
    `${JSON.stringify(report, null, 2)}\n`,
    'utf8'
  );

  if (!report.ok) {
    console.error('[validate] FAILED:', JSON.stringify(report.failures, null, 2));
    process.exitCode = 1;
    return;
  }

  // 9. Pack prices.sqlite.gz & manifest.json
  const versionTag = formatDateTag(now);
  const packed = await packArtifacts({
    sqlitePath,
    idRegistryGzPath: idRegistryOutPath,
    idRegistryMeta,
    distDir: options.distDir,
    meta,
    versionTag,
    releaseProvider,
    previousManifestPath: options.previousManifestPath
  });

  const elapsedSec = ((Date.now() - tStart) / 1000).toFixed(1);
  console.log('\n=== PIPELINE SUMMARY ===');
  console.log(`Status:               OK (${elapsedSec}s)`);
  console.log(`Price source:         ${report.priceSource} (buylist_qty_verified=${report.buylistQtyVerified})`);
  console.log(`Total cards:          ${report.totalCards}`);
  console.log(`Playable coverage:    ${report.pricedPlayableCards}/${report.playableCards} (${report.coveragePercent.toFixed(2)}%)`);
  console.log(`Buylist populated:    ${report.buylistPopulatedCount}`);
  console.log(`Golden suite:         ${report.goldenPassed}/${report.goldenTotal}`);
  console.log(`Batch 9-card lookup:  median=${report.batchLookupMedianMs.toFixed(3)}ms, p95=${report.batchLookupP95Ms.toFixed(3)}ms`);
  console.log(`prices.sqlite raw:    ${(packed.manifest.prices_db.size_raw_bytes / (1024 * 1024)).toFixed(2)} MB`);
  console.log(`prices.sqlite.gz:     ${(packed.manifest.prices_db.size_gz_bytes / (1024 * 1024)).toFixed(2)} MB`);
  console.log(`id_registry.tsv.gz:   ${(packed.manifest.id_registry.size_gz_bytes / (1024 * 1024)).toFixed(2)} MB`);
  if (report.warnings.length > 0) {
    console.log('Warnings:');
    for (const w of report.warnings) {
      console.log(`  - ${w}`);
    }
  }
}

run().catch((err) => {
  console.error('[cli] fatal error:', err);
  process.exitCode = 1;
});
