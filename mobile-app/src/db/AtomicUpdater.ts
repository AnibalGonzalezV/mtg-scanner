import * as FileSystem from 'expo-file-system/legacy';
import {
  gunzipNativeFile,
  reloadDeltaIndexNative,
  sha256NativeFile
} from '../scanner/MtgVisionBridge';
import { PriceDatabase, priceDb } from './PriceDatabase';
import {
  runAtomicUpdate,
  type ActivePointer,
  type AtomicUpdateOutcome,
  type ManifestV1Like
} from './AtomicUpdaterCore';

const POINTER_FILENAME = 'active_db.json';

/**
 * Set via EXPO_PUBLIC_MANIFEST_URL in release builds (GitHub Releases `data-latest/manifest.json`
 * or Cloudflare R2). When unset/offline, app seamlessly uses local files in `files/mtg_assets/`.
 */
export const DEFAULT_MANIFEST_URL: string | null =
  process.env.EXPO_PUBLIC_MANIFEST_URL?.trim() || null;

function stripFileScheme(uri: string): string {
  return uri.startsWith('file://') ? uri.slice('file://'.length) : uri;
}

export async function readActivePointer(baseDirUri: string): Promise<ActivePointer | null> {
  const ptrUri = `${baseDirUri}${POINTER_FILENAME}`;
  try {
    const info = await FileSystem.getInfoAsync(ptrUri);
    if (!info.exists) return null;
    const raw = await FileSystem.readAsStringAsync(ptrUri);
    return JSON.parse(raw) as ActivePointer;
  } catch {
    return null;
  }
}

export async function syncAssetsAtomically(
  baseDirUri: string,
  manifestUrl: string | null = DEFAULT_MANIFEST_URL
): Promise<AtomicUpdateOutcome> {
  const fsDir = stripFileScheme(baseDirUri);

  return runAtomicUpdate({
    supportedSchemaVersion: 1,
    minCards: 80000,
    fetchManifest: async (etag) => {
      if (!manifestUrl) return null;
      const headers: Record<string, string> = { Accept: 'application/json' };
      if (etag) headers['If-None-Match'] = etag;
      const res = await fetch(manifestUrl, { headers });
      if (res.status === 304) return { notModified: true, etag };
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching manifest`);
      const nextEtag = res.headers.get('etag') ?? undefined;
      const manifest = (await res.json()) as ManifestV1Like;
      return { notModified: false, etag: nextEtag, manifest };
    },
    readPointer: () => readActivePointer(baseDirUri),
    writePointerAtomic: async (ptr) => {
      const tmpUri = `${baseDirUri}${POINTER_FILENAME}.tmp`;
      const finalUri = `${baseDirUri}${POINTER_FILENAME}`;
      await FileSystem.writeAsStringAsync(tmpUri, JSON.stringify(ptr, null, 2));
      await FileSystem.moveAsync({ from: tmpUri, to: finalUri });
    },
    downloadToPart: async (url, partName) => {
      const dl = FileSystem.createDownloadResumable(url, `${baseDirUri}${partName}`);
      const res = await dl.downloadAsync();
      if (!res || res.status < 200 || res.status >= 300) {
        throw new Error(`Download failed (${res?.status ?? 'no response'}) for ${url}`);
      }
    },
    sha256: (fileName) => sha256NativeFile(stripFileScheme(`${baseDirUri}${fileName}`)),
    gunzip: async (srcGzName, destName) => {
      await gunzipNativeFile(
        stripFileScheme(`${baseDirUri}${srcGzName}`),
        stripFileScheme(`${baseDirUri}${destName}`)
      );
    },
    verifySqlite: (fileName, expectedSchema, minCards) =>
      PriceDatabase.verifyCandidateDatabase(fileName, fsDir, expectedSchema, minCards),
    hotSwapDb: async (newFileName) => {
      await priceDb.hotSwapTo(newFileName, fsDir);
    },
    reloadDeltaIndex: (deltaFileName) =>
      reloadDeltaIndexNative(stripFileScheme(`${baseDirUri}${deltaFileName}`)),
    removeFile: async (fileName) => {
      await FileSystem.deleteAsync(`${baseDirUri}${fileName}`, { idempotent: true });
    }
  });
}
