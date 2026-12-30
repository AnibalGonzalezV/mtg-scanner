const USD_DECIMAL_RE = /^\s*\$?\s*(\d+)(?:\.(\d+))?\s*$/;

/**
 * Converts a USD price string or number (e.g. "14.50", "$3.2", 0.35) into exact integer cents.
 * Avoids IEEE-754 floating-point drift (e.g. 19.99 * 100 === 1998.9999999999998).
 * Returns null for empty, invalid, negative, or zero values (unless allowZero is true).
 */
export function parseUsdToCents(
  raw: string | number | null | undefined,
  options: { allowZero?: boolean } = {}
): number | null {
  if (raw === null || raw === undefined) {
    return null;
  }

  let normalized: string;
  if (typeof raw === 'number') {
    if (!Number.isFinite(raw) || raw < 0) {
      return null;
    }
    normalized = raw.toFixed(2);
  } else {
    normalized = raw.replaceAll(',', '').trim();
  }

  if (normalized.length === 0) {
    return null;
  }

  const match = USD_DECIMAL_RE.exec(normalized);
  if (!match) {
    return null;
  }

  const dollarsPart = match[1];
  if (dollarsPart === undefined) {
    return null;
  }
  const fracPart = match[2] ?? '';

  const dollars = Number.parseInt(dollarsPart, 10);
  if (!Number.isSafeInteger(dollars)) {
    return null;
  }

  const paddedFrac = (fracPart + '00').slice(0, 2);
  let cents = dollars * 100 + Number.parseInt(paddedFrac, 10);

  // Half-up rounding if source provides >2 decimal digits
  if (fracPart.length > 2) {
    const thirdDigit = Number.parseInt(fracPart[2] ?? '0', 10);
    if (thirdDigit >= 5) {
      cents += 1;
    }
  }

  if (!Number.isSafeInteger(cents)) {
    return null;
  }

  if (cents === 0 && !options.allowZero) {
    return null;
  }

  return cents;
}

/**
 * Parses Card Kingdom's stringified boolean ("true"/"false") or native boolean.
 */
export function parseCkBoolean(raw: string | boolean | null | undefined): boolean {
  if (typeof raw === 'boolean') {
    return raw;
  }
  if (typeof raw === 'string') {
    return raw.trim().toLowerCase() === 'true';
  }
  return false;
}

/**
 * Formats integer cents as USD string (for logs/reports).
 */
export function formatCentsUsd(cents: number | null | undefined): string {
  if (cents === null || cents === undefined) {
    return 'N/A';
  }
  const dollars = Math.floor(cents / 100);
  const rem = Math.abs(cents % 100)
    .toString()
    .padStart(2, '0');
  return `$${dollars}.${rem}`;
}
