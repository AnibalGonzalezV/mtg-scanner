import { createWriteStream } from 'node:fs';
import { mkdir, rename, stat, unlink } from 'node:fs/promises';
import { dirname } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

export const DEFAULT_USER_AGENT =
  'MtgScannerDataPipeline/0.1 (+https://github.com/mtg-scanner)';

export interface RetryOptions {
  retries?: number;
  baseDelayMs?: number;
  timeoutMs?: number;
  headers?: Record<string, string>;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseRetryAfterMs(headerVal: string | null): number | null {
  if (!headerVal) return null;
  const seconds = Number(headerVal);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(seconds * 1000, 30_000);
  }
  const dateMs = Date.parse(headerVal);
  if (!Number.isNaN(dateMs)) {
    return Math.min(Math.max(0, dateMs - Date.now()), 30_000);
  }
  return null;
}

export async function fetchWithRetry(
  url: string,
  options: RetryOptions = {}
): Promise<Response> {
  const retries = options.retries ?? 3;
  const baseDelayMs = options.baseDelayMs ?? 1200;
  const timeoutMs = options.timeoutMs ?? 60_000;
  const headers: Record<string, string> = {
    'User-Agent': DEFAULT_USER_AGENT,
    Accept: 'application/json',
    ...options.headers
  };

  let lastError: unknown;

  for (let attempt = 1; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await fetch(url, {
        headers,
        signal: controller.signal,
        redirect: 'follow'
      });

      if (response.ok) {
        clearTimeout(timer);
        return response;
      }

      // Do not retry 404 (caller may treat missing release asset as initial bootstrap)
      if (response.status === 404 || (response.status >= 400 && response.status < 429 && response.status !== 408)) {
        clearTimeout(timer);
        throw new HttpStatusError(response.status, url, `HTTP ${response.status} fetching ${url}`);
      }

      const retryAfterMs = parseRetryAfterMs(response.headers.get('retry-after'));
      await response.body?.cancel();
      clearTimeout(timer);

      lastError = new HttpStatusError(
        response.status,
        url,
        `HTTP ${response.status} fetching ${url} (attempt ${attempt}/${retries})`
      );

      if (attempt < retries) {
        const delay = retryAfterMs ?? baseDelayMs * 2 ** (attempt - 1);
        console.warn(`[http] retrying ${url} in ${delay}ms (status ${response.status})`);
        await sleep(delay);
      }
    } catch (err) {
      clearTimeout(timer);
      if (err instanceof HttpStatusError && err.status === 404) {
        throw err;
      }
      if (err instanceof HttpStatusError && err.status >= 400 && err.status < 429 && err.status !== 408) {
        throw err;
      }
      lastError = err;
      if (attempt < retries) {
        const delay = baseDelayMs * 2 ** (attempt - 1);
        console.warn(`[http] retrying ${url} in ${delay}ms after error:`, (err as Error).message);
        await sleep(delay);
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error(`Failed fetching ${url} after ${retries} attempts`);
}

export class HttpStatusError extends Error {
  constructor(
    public readonly status: number,
    public readonly url: string,
    message: string
  ) {
    super(message);
    this.name = 'HttpStatusError';
  }
}

export interface DownloadOptions {
  useCache?: boolean;
  maxAgeMs?: number;
  timeoutMs?: number;
  retries?: number;
  headers?: Record<string, string>;
}

/**
 * Streams a remote URL to destPath atomically (writes .part then renames).
 * Returns true if downloaded fresh, false if reused from cache.
 */
export async function downloadToFile(
  url: string,
  destPath: string,
  options: DownloadOptions = {}
): Promise<boolean> {
  const maxAgeMs = options.maxAgeMs ?? 20 * 60 * 60 * 1000;

  if (options.useCache) {
    try {
      const info = await stat(destPath);
      if (info.size > 0 && Date.now() - info.mtimeMs <= maxAgeMs) {
        console.log(`[cache] reusing ${destPath} (${(info.size / (1024 * 1024)).toFixed(2)} MB)`);
        return false;
      }
    } catch {
      // Cache miss, proceed with download
    }
  }

  await mkdir(dirname(destPath), { recursive: true });
  const partPath = `${destPath}.part`;

  const response = await fetchWithRetry(url, {
    retries: options.retries ?? 3,
    timeoutMs: options.timeoutMs ?? 300_000,
    headers: options.headers
  });

  if (!response.body) {
    throw new Error(`Empty response body for ${url}`);
  }

  try {
    const nodeReadable = Readable.fromWeb(response.body as import('node:stream/web').ReadableStream);
    const outStream = createWriteStream(partPath);
    await pipeline(nodeReadable, outStream);
    await rename(partPath, destPath);
    return true;
  } catch (err) {
    await unlink(partPath).catch(() => undefined);
    throw err;
  }
}
