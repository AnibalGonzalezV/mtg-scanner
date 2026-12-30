const UUID_HEX_RE = /^[0-9a-f]{32}$/i;

/**
 * Converts a canonical UUID string (with or without hyphens) into a compact 16-byte Uint8Array
 * for storing scryfall_id as BLOB(16) in SQLite.
 */
export function uuidToBytes(uuid: string): Uint8Array {
  const hex = uuid.trim().replaceAll('-', '');
  if (!UUID_HEX_RE.test(hex)) {
    throw new Error(`Invalid UUID format: "${uuid}"`);
  }
  const bytes = new Uint8Array(16);
  for (let i = 0; i < 16; i++) {
    bytes[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

/**
 * Converts a 16-byte BLOB back into a canonical lowercase hyphenated UUID string (8-4-4-4-12).
 */
export function bytesToUuid(bytes: Uint8Array): string {
  if (bytes.byteLength !== 16) {
    throw new Error(`Expected 16-byte UUID buffer, got ${bytes.byteLength} bytes`);
  }
  let hex = '';
  for (let i = 0; i < 16; i++) {
    hex += bytes[i]!.toString(16).padStart(2, '0');
  }
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}
