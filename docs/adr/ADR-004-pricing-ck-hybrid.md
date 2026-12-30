# ADR-004: Estrategia Híbrida de Precios (Card Kingdom API v2 + Fallback MTGJSON)

- **Estado:** Aprobado (actualizado con regla explícita `qty_buying` en fallback MTGJSON)
- **Fecha:** 2026-12-30

## Contexto

Necesitamos precios diarios en USD (retail NM y buylist Normal/Foil/Etched) de Card Kingdom sin scraping, con costo `$0`, alta cobertura y resiliencia si el endpoint de Card Kingdom falla o bloquea un runner de GitHub Actions.

## Decisión

1. **Catálogo base:** Scryfall Bulk Data **`default_cards`** (archivo `.jsonl.gz` en streaming, ~56 MB comprimido). Se descarta `all_cards` porque duplica impresiones en múltiples idiomas sin aportar valor de cotización USD ni variedad visual extra (mientras `default_cards` sí conserva artes exclusivos no ingleses). Se filtran `digital !== true` y `games` incluye `"paper"`.
2. **Fuente primaria de precios:** `https://api.cardkingdom.com/api/v2/pricelist`.
   - Parseo exacto de strings numéricos a **enteros en centavos USD (`INTEGER`)** sin punto flotante IEEE 754.
   - Retail NM: prefiere `condition_values.nm_price` si es `> 0`, fallback a `price_retail`.
   - Consolidación determinista por `scryfall_id` en columnas separadas (`normal`, `foil`, `etched`), priorizando `variation === ""` (edición estándar) sobre variantes especiales.
   - Cartas *Foil-Only* / *Etched-Only*: se asigna `default_finish` al acabado disponible para que la píldora AR no muestre `N/A`.
3. **Regla de `qty_buying` según fuente (`price_source`):**
   - **`cardkingdom_api_v2`:** Card Kingdom suele reportar `price_buy: "0.01"` con `qty_buying: 0` cuando no está comprando la carta. Si `qty_buying <= 0`, los campos `buylist_*_cents` se guardan como `NULL`. Se registra en `meta`: `buylist_qty_verified = '1'`.
   - **`mtgjson_fallback`:** `AllPricesToday.json` **no expone `qty_buying`**. En este modo:
     - `normalizer.ts` conserva los valores positivos de buylist reportados por MTGJSON (`> 0`) y convierte `<= 0` o ausentes a `NULL`.
     - Se registra en `meta`: `buylist_qty_verified = '0'`.
     - `validator.ts` adapta explícitamente sus aserciones para `price_source === 'mtgjson_fallback'`: no exige `buylist_qty_verified === '1'` ni aplica la regla de `qty_buying == 0`, validando en cambio coherencia estructural, valores positivos cuando no son `NULL` y cobertura general para evitar falsos fallos del workflow.
4. **Fuente secundaria (circuit-breaker):** MTGJSON (`AllPricesToday.json.gz` + `AllIdentifiers.json.gz` parseado en streaming para mapear `uuid -> scryfallId`). Solo se descarga cuando Card Kingdom API v2 falla o se invoca `--force-mtgjson`.

## Consecuencias

- Máxima fidelidad diaria cuando Card Kingdom API v2 responde correctamente.
- Cero interrupciones de publicación diaria ante caídas transitorias o WAF en GitHub Actions, manteniendo transparencia en `manifest.json` (`price_source`) y en la app (`buylist_qty_verified`).
