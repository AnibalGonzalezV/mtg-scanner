import { createReadStream } from 'node:fs';
import { join } from 'node:path';
import readline from 'node:readline';
import { createGunzip } from 'node:zlib';
import type { ScryfallCardRaw } from '../types.js';
import { downloadToFile, fetchWithRetry } from '../utils/http.js';

export const SCRYFALL_BULK_DEFAULT_CARDS_URL =
  'https://api.scryfall.com/bulk-data/default-cards';

export interface ScryfallBulkMeta {
  type: string;
  updated_at: string;
  jsonl_download_uri?: string;
  download_uri?: string;
  compressed_size?: number;
  size?: number;
}

export async function fetchScryfallBulkMeta(): Promise<ScryfallBulkMeta> {
  const response = await fetchWithRetry(SCRYFALL_BULK_DEFAULT_CARDS_URL, {
    timeoutMs: 30_000
  });
  const meta = (await response.json()) as ScryfallBulkMeta;
  if (!meta.jsonl_download_uri && !meta.download_uri) {
    throw new Error('Scryfall bulk metadata missing jsonl_download_uri and download_uri');
  }
  return meta;
}

export async function downloadScryfallDefaultCards(options: {
  tmpDir: string;
  useCache: boolean;
  skipDownload: boolean;
}): Promise<{ filePath: string; updatedAt: string; format: 'jsonl.gz' | 'json' }> {
  const jsonlGzPath = join(options.tmpDir, 'scryfall_default_cards.jsonl.gz');
  const jsonPath = join(options.tmpDir, 'scryfall_default_cards.json');

  if (options.skipDownload) {
    return {
      filePath: jsonlGzPath,
      updatedAt: new Date().toISOString(),
      format: 'jsonl.gz'
    };
  }

  const meta = await fetchScryfallBulkMeta();

  if (meta.jsonl_download_uri) {
    const downloaded = await downloadToFile(meta.jsonl_download_uri, jsonlGzPath, {
      useCache: options.useCache,
      timeoutMs: 300_000,
      headers: { Accept: 'application/octet-stream' }
    });
    console.log(
      `[scryfall] ${downloaded ? 'downloaded' : 'cached'} default_cards jsonl.gz (updated_at=${meta.updated_at})`
    );
    return { filePath: jsonlGzPath, updatedAt: meta.updated_at, format: 'jsonl.gz' };
  }

  // Defensive fallback if Scryfall ever returns download_uri only
  const uri = meta.download_uri!;
  await downloadToFile(uri, jsonPath, {
    useCache: options.useCache,
    timeoutMs: 300_000
  });
  return { filePath: jsonPath, updatedAt: meta.updated_at, format: 'json' };
}

export interface ScryfallStreamStats {
  totalRead: number;
  totalKept: number;
  skippedDigital: number;
  skippedNonPaper: number;
}

/**
 * Streams Scryfall default_cards (.jsonl.gz preferred) line by line keeping peak RAM tiny.
 * Filters out strictly digital cards and non-paper cards.
 */
export async function streamScryfallPaperCards(
  filePath: string,
  format: 'jsonl.gz' | 'json',
  onCard: (card: ScryfallCardRaw) => void
): Promise<ScryfallStreamStats> {
  const stats: ScryfallStreamStats = {
    totalRead: 0,
    totalKept: 0,
    skippedDigital: 0,
    skippedNonPaper: 0
  };

  const rawStream = createReadStream(filePath);
  const input = format === 'jsonl.gz' ? rawStream.pipe(createGunzip()) : rawStream;
  const rl = readline.createInterface({ input, crlfDelay: Infinity });

  for await (const rawLine of rl) {
    let line = rawLine.trim();
    if (line.length === 0 || line === '[' || line === ']') continue;
    if (format === 'json' && line.endsWith(',')) {
      line = line.slice(0, -1);
    }
    if (!line.startsWith('{')) continue;

    const card = JSON.parse(line) as ScryfallCardRaw;
    stats.totalRead++;

    if (card.digital === true) {
      stats.skippedDigital++;
      continue;
    }
    if (!Array.isArray(card.games) || !card.games.includes('paper')) {
      stats.skippedNonPaper++;
      continue;
    }

    stats.totalKept++;
    onCard(card);
  }

  return stats;
}
