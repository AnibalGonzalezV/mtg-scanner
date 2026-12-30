import { z } from 'zod';

export type PriceSource = 'cardkingdom_api_v2' | 'mtgjson_fallback';

export type CardFinish = 'normal' | 'foil' | 'etched';

export interface ScryfallCardFaceRaw {
  name?: string;
  illustration_id?: string;
  artist?: string;
  image_uris?: Record<string, string>;
}

export interface ScryfallCardRaw {
  id: string;
  oracle_id?: string;
  illustration_id?: string;
  name: string;
  set: string;
  set_name: string;
  set_type?: string;
  collector_number: string;
  rarity: string;
  layout: string;
  released_at?: string;
  digital?: boolean;
  games?: string[];
  frame: string;
  frame_effects?: string[];
  border_color: string;
  finishes?: string[];
  artist?: string;
  image_uris?: Record<string, string>;
  card_faces?: ScryfallCardFaceRaw[];
  security_stamp?: string;
  lang?: string;
}

export interface CardKingdomConditionValues {
  nm_price?: string | number | null;
  nm_qty?: number | null;
  ex_price?: string | number | null;
  vg_price?: string | number | null;
  g_price?: string | number | null;
}

export interface CardKingdomRawEntry {
  id: number;
  sku?: string;
  scryfall_id?: string | null;
  url?: string;
  name: string;
  variation?: string | null;
  edition?: string;
  is_foil: string | boolean;
  price_retail?: string | number | null;
  qty_retail?: number | null;
  price_buy?: string | number | null;
  qty_buying?: number | null;
  condition_values?: CardKingdomConditionValues;
}

export interface FinishPriceSlot {
  retailCents: number | null;
  buylistCents: number | null;
  qtyRetail: number;
  qtyBuying: number | null;
  isStandardVariation: boolean;
  ckEntryId: number | null;
}

export interface PriceBundle {
  scryfallId: string;
  normal: FinishPriceSlot | null;
  foil: FinishPriceSlot | null;
  etched: FinishPriceSlot | null;
  /**
   * True when source exposes reliable qty_buying (Card Kingdom API v2).
   * False when source lacks qty_buying (MTGJSON AllPricesToday fallback).
   */
  buylistQtyKnown: boolean;
}

export interface NormalizedCardRow {
  id: number;
  scryfall_id: string;
  oracle_id: string | null;
  art_group_id: string;
  name: string;
  set_code: string;
  set_name: string;
  collector_number: string;
  rarity: string;
  layout: string;
  is_dfc: 0 | 1;
  frame_version: string;
  is_borderless: 0 | 1;
  is_retro: 0 | 1;
  is_showcase: 0 | 1;
  artist: string;
  default_finish: CardFinish;
  price_normal_cents: number | null;
  price_foil_cents: number | null;
  price_etched_cents: number | null;
  buylist_normal_cents: number | null;
  buylist_foil_cents: number | null;
  buylist_etched_cents: number | null;
  updated_at: number;
}

export interface BuildMetadata {
  schemaVersion: number;
  generatedAtUtc: string;
  priceSource: PriceSource;
  buylistQtyVerified: boolean;
  scryfallBulkUpdatedAt: string;
  ckCreatedAt: string | null;
  catalogCutoffDate: string | null;
  cardCount: number;
}

export const ManifestVectorArtifactSchema = z.object({
  version: z.string(),
  cutoff_date: z.string().optional(),
  url: z.string().url(),
  sha256_gz: z.string().min(64).max(64),
  size_gz_bytes: z.number().int().nonnegative(),
  vector_count: z.number().int().nonnegative()
});

export const ManifestV1Schema = z.object({
  manifest_version: z.literal(1),
  min_app_version: z.string(),
  generated_at_utc: z.string(),
  price_source: z.enum(['cardkingdom_api_v2', 'mtgjson_fallback']),
  buylist_qty_verified: z.boolean(),
  prices_db: z.object({
    version: z.string(),
    schema_version: z.number().int().positive(),
    url: z.string().url(),
    sha256_gz: z.string().length(64),
    sha256_raw: z.string().length(64),
    size_gz_bytes: z.number().int().positive(),
    size_raw_bytes: z.number().int().positive(),
    card_count: z.number().int().positive()
  }),
  id_registry: z.object({
    version: z.string(),
    url: z.string().url(),
    sha256_gz: z.string().length(64),
    size_gz_bytes: z.number().int().positive(),
    entry_count: z.number().int().positive()
  }),
  vector_index: z
    .object({
      embedder_model_version: z.string(),
      base: ManifestVectorArtifactSchema.nullable(),
      delta: ManifestVectorArtifactSchema.nullable()
    })
    .nullable()
});

export type ManifestV1 = z.infer<typeof ManifestV1Schema>;

export const GoldenCardExpectationSchema = z.object({
  label: z.string().min(1),
  category: z.enum([
    'borderless',
    'retro',
    'showcase',
    'secret_lair',
    'foil_only',
    'etched',
    'dfc_transform',
    'dfc_modal',
    'split_adventure',
    'same_art_reprint',
    'special_collector'
  ]),
  scryfall_id: z.string().uuid(),
  expected_set_code: z.string().min(2),
  expected_name_contains: z.string().min(1),
  expected_is_dfc: z.boolean().optional(),
  expected_is_borderless: z.boolean().optional(),
  expected_is_retro: z.boolean().optional(),
  expected_is_showcase: z.boolean().optional(),
  expected_default_finish: z.enum(['normal', 'foil', 'etched']).optional(),
  expected_collector_number: z.string().optional(),
  min_art_group_count: z.number().int().min(1).optional(),
  require_retail_price: z.boolean().optional(),
  require_foil_or_etched_price: z.boolean().optional(),
  require_no_normal_price: z.boolean().optional()
});

export type GoldenCardExpectation = z.infer<typeof GoldenCardExpectationSchema>;
export const GoldenSuiteSchema = z.array(GoldenCardExpectationSchema).min(50);

export interface ValidationFailure {
  code: string;
  message: string;
  card?: string;
}

export interface ValidationReport {
  ok: boolean;
  priceSource: PriceSource;
  buylistQtyVerified: boolean;
  totalCards: number;
  playableCards: number;
  pricedPlayableCards: number;
  coveragePercent: number;
  buylistPopulatedCount: number;
  goldenTotal: number;
  goldenPassed: number;
  batchLookupMedianMs: number;
  batchLookupP95Ms: number;
  failures: ValidationFailure[];
  warnings: string[];
}

export interface PipelineOptions {
  useCache: boolean;
  forceMtgjson: boolean;
  skipDownload: boolean;
  validateOnly: boolean;
  tmpDir: string;
  distDir: string;
  registryUrl: string | null;
  releaseBaseUrl: string;
  goldenPath: string;
  previousManifestPath: string | null;
  minCards: number;
  minCoveragePercent: number;
}
