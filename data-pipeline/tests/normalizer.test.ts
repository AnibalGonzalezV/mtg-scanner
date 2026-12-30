import { describe, expect, it } from 'vitest';
import { consolidateCardKingdomEntries } from '../src/sources/cardkingdom.js';
import { normalizeCard } from '../src/transform/normalizer.js';
import type { CardKingdomRawEntry, PriceBundle, ScryfallCardRaw } from '../src/types.js';

function makeBaseCard(overrides: Partial<ScryfallCardRaw> = {}): ScryfallCardRaw {
  return {
    id: '11111111-1111-4111-8111-111111111111',
    oracle_id: '22222222-2222-4222-8222-222222222222',
    illustration_id: '33333333-3333-4333-8333-333333333333',
    name: 'Test Card',
    set: 'mh3',
    set_name: 'Modern Horizons 3',
    collector_number: '100',
    rarity: 'rare',
    layout: 'normal',
    released_at: '2024-06-14',
    digital: false,
    games: ['paper'],
    frame: '2015',
    frame_effects: [],
    border_color: 'black',
    finishes: ['nonfoil', 'foil'],
    artist: 'Artist Name',
    ...overrides
  };
}

describe('consolidateCardKingdomEntries', () => {
  it('consolidates normal, foil, and etched rows and suppresses inactive buylist (qty_buying=0)', () => {
    const entries: CardKingdomRawEntry[] = [
      {
        id: 1,
        sku: 'MH3-100',
        scryfall_id: '11111111-1111-4111-8111-111111111111',
        url: 'mtg/modern-horizons-3/test-card',
        name: 'Test Card',
        variation: '',
        is_foil: 'false',
        price_retail: '10.00',
        qty_retail: 5,
        price_buy: '0.01',
        qty_buying: 0,
        condition_values: { nm_price: '12.50' }
      },
      {
        id: 2,
        sku: 'MH3-100F',
        scryfall_id: '11111111-1111-4111-8111-111111111111',
        url: 'mtg/modern-horizons-3/test-card-foil',
        name: 'Test Card',
        variation: '',
        is_foil: 'true',
        price_retail: '18.00',
        qty_retail: 2,
        price_buy: '9.25',
        qty_buying: 4,
        condition_values: { nm_price: '19.99' }
      },
      {
        id: 3,
        sku: 'MH3-100-ETCH',
        scryfall_id: '11111111-1111-4111-8111-111111111111',
        url: 'mtg/modern-horizons-3/test-card-foil-etched',
        name: 'Test Card',
        variation: 'Foil Etched',
        is_foil: 'true',
        price_retail: '25.00',
        qty_retail: 1,
        price_buy: '12.00',
        qty_buying: 1,
        condition_values: { nm_price: '25.00' }
      }
    ];

    const res = consolidateCardKingdomEntries(entries);
    const bundle = res.pricesByScryfallId.get('11111111-1111-4111-8111-111111111111');
    expect(bundle).toBeDefined();
    expect(bundle?.normal?.retailCents).toBe(1250);
    expect(bundle?.normal?.buylistCents).toBeNull();
    expect(bundle?.foil?.retailCents).toBe(1999);
    expect(bundle?.foil?.buylistCents).toBe(925);
    expect(bundle?.etched?.retailCents).toBe(2500);
    expect(bundle?.etched?.buylistCents).toBe(1200);
    expect(bundle?.buylistQtyKnown).toBe(true);
  });

  it('prefers standard variation over signed/special variation on collision', () => {
    const entries: CardKingdomRawEntry[] = [
      {
        id: 10,
        scryfall_id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
        name: 'Sol Ring',
        variation: 'Signed',
        is_foil: 'false',
        price_retail: '50.00',
        qty_retail: 1,
        price_buy: '0.00',
        qty_buying: 0
      },
      {
        id: 11,
        scryfall_id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
        name: 'Sol Ring',
        variation: '',
        is_foil: 'false',
        price_retail: '2.49',
        qty_retail: 20,
        price_buy: '1.00',
        qty_buying: 10
      }
    ];
    const res = consolidateCardKingdomEntries(entries);
    const bundle = res.pricesByScryfallId.get('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa');
    expect(bundle?.normal?.retailCents).toBe(249);
    expect(bundle?.normal?.buylistCents).toBe(100);
  });
});

describe('normalizeCard', () => {
  it('classifies visual DFCs vs split/adventure cards accurately', () => {
    const transform = makeBaseCard({
      layout: 'transform',
      illustration_id: undefined,
      artist: undefined,
      card_faces: [
        { name: 'Front', illustration_id: 'face-0-art', artist: 'A', image_uris: { normal: 'x' } },
        { name: 'Back', illustration_id: 'face-1-art', artist: 'B', image_uris: { normal: 'y' } }
      ]
    });
    const adventure = makeBaseCard({
      layout: 'adventure',
      image_uris: { normal: 'front' },
      card_faces: [{ name: 'Creature' }, { name: 'Spell' }]
    });

    const rowTransform = normalizeCard(transform, 1, null, 'cardkingdom_api_v2', 1700000000);
    const rowAdventure = normalizeCard(adventure, 2, null, 'cardkingdom_api_v2', 1700000000);

    expect(rowTransform.is_dfc).toBe(1);
    expect(rowTransform.art_group_id).toBe('face-0-art');
    expect(rowTransform.artist).toBe('A');
    expect(rowAdventure.is_dfc).toBe(0);
  });

  it('sets default_finish=foil for foil-only cards', () => {
    const card = makeBaseCard({ finishes: ['foil'] });
    const bundle: PriceBundle = {
      scryfallId: card.id,
      normal: null,
      foil: {
        retailCents: 1800,
        buylistCents: 900,
        qtyRetail: 3,
        qtyBuying: 2,
        isStandardVariation: true,
        ckEntryId: 99
      },
      etched: null,
      buylistQtyKnown: true
    };
    const row = normalizeCard(card, 5, bundle, 'cardkingdom_api_v2', 1700000000);
    expect(row.default_finish).toBe('foil');
    expect(row.price_normal_cents).toBeNull();
    expect(row.price_foil_cents).toBe(1800);
  });

  it('preserves positive buylist in mtgjson_fallback even when qtyBuying is null', () => {
    const card = makeBaseCard();
    const bundle: PriceBundle = {
      scryfallId: card.id,
      normal: {
        retailCents: 1000,
        buylistCents: 450,
        qtyRetail: 0,
        qtyBuying: null,
        isStandardVariation: true,
        ckEntryId: null
      },
      foil: null,
      etched: null,
      buylistQtyKnown: false
    };

    const rowCk = normalizeCard(card, 1, bundle, 'cardkingdom_api_v2', 1700000000);
    expect(rowCk.buylist_normal_cents).toBeNull();

    const rowMtgjson = normalizeCard(card, 1, bundle, 'mtgjson_fallback', 1700000000);
    expect(rowMtgjson.buylist_normal_cents).toBe(450);
  });
});
