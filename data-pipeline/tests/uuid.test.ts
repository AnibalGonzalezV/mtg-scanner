import { describe, expect, it } from 'vitest';
import { bytesToUuid, uuidToBytes } from '../src/utils/uuid.js';

describe('uuid BLOB(16) helpers', () => {
  it('round-trips canonical UUID strings cleanly', () => {
    const id = '4a7ef286-666f-4a35-9d3f-12a0e888e35a';
    const bytes = uuidToBytes(id);
    expect(bytes.byteLength).toBe(16);
    expect(bytesToUuid(bytes)).toBe(id);
  });

  it('accepts uppercase UUIDs and normalizes to lowercase', () => {
    const upper = '4A7EF286-666F-4A35-9D3F-12A0E888E35A';
    expect(bytesToUuid(uuidToBytes(upper))).toBe(upper.toLowerCase());
  });

  it('rejects malformed UUID strings and wrong buffer lengths', () => {
    expect(() => uuidToBytes('not-a-uuid')).toThrow();
    expect(() => bytesToUuid(new Uint8Array(15))).toThrow();
  });
});
