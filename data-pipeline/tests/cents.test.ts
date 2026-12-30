import { describe, expect, it } from 'vitest';
import { formatCentsUsd, parseCkBoolean, parseUsdToCents } from '../src/utils/cents.js';

describe('parseUsdToCents', () => {
  it('parses decimal strings accurately without float drift', () => {
    expect(parseUsdToCents('19.99')).toBe(1999);
    expect(parseUsdToCents('14.50')).toBe(1450);
    expect(parseUsdToCents('0.35')).toBe(35);
    expect(parseUsdToCents('$1,234.56')).toBe(123456);
    expect(parseUsdToCents('3.2')).toBe(320);
    expect(parseUsdToCents('7')).toBe(700);
    expect(parseUsdToCents('1.235')).toBe(124);
  });

  it('handles numeric inputs and invalid/empty/zero values', () => {
    expect(parseUsdToCents(19.99)).toBe(1999);
    expect(parseUsdToCents(0)).toBeNull();
    expect(parseUsdToCents(0, { allowZero: true })).toBe(0);
    expect(parseUsdToCents('0.00')).toBeNull();
    expect(parseUsdToCents('')).toBeNull();
    expect(parseUsdToCents(null)).toBeNull();
    expect(parseUsdToCents(undefined)).toBeNull();
    expect(parseUsdToCents('-5.00')).toBeNull();
    expect(parseUsdToCents('N/A')).toBeNull();
  });
});

describe('parseCkBoolean', () => {
  it('parses Card Kingdom stringified booleans', () => {
    expect(parseCkBoolean('true')).toBe(true);
    expect(parseCkBoolean('TRUE')).toBe(true);
    expect(parseCkBoolean('false')).toBe(false);
    expect(parseCkBoolean(true)).toBe(true);
    expect(parseCkBoolean(false)).toBe(false);
    expect(parseCkBoolean(null)).toBe(false);
  });
});

describe('formatCentsUsd', () => {
  it('formats cents to USD string', () => {
    expect(formatCentsUsd(1450)).toBe('$14.50');
    expect(formatCentsUsd(5)).toBe('$0.05');
    expect(formatCentsUsd(null)).toBe('N/A');
  });
});
