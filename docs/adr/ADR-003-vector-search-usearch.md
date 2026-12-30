# ADR-003: Motor de Búsqueda Vectorial Local (`USearch`)

- **Estado:** Aprobado
- **Fecha:** 2026-12-30

## Contexto

Buscar ~110.000–114.000 impresiones de Scryfall (incluyendo ambas caras de cartas DFC) en vectores `INT8` de 128 dimensiones en `< 2 ms` por carta en ARM64, con baja RAM y sin costo de servidor.

## Opciones Evaluadas

- **`USearch` (Apache 2.0, header-only C++):** HNSW verdadero $O(\log N)$, cuantización `i8`, SIMD ARM NEON (`SimSIMD`), carga zero-copy `mmap` (`index.view()`), **0.4–1.5 ms** por consulta.
- **`sqlite-vec` (MIT/Apache 2.0):** solo fuerza bruta $O(N)$ (`vec0`), 18–40 ms por carta (160–360 ms para 9 cartas), rompe el presupuesto de `< 80 ms`.

## Decisión

Embeber **`USearch` header-only en C++** dentro del Nitro Module nativo con:
- Métrica `cos` sobre vectores L2-normalizados, cuantización `i8`, `d = 128`, `M = 16`, `expansion_add = 128`, `expansion_search = 64`.
- Clave `uint32_t` empaquetada como `(cards.id << 1) | face_index` (`face_index ∈ {0, 1}`), permitiendo recuperar `cards.id` con `key >> 1`.
- Búsqueda dual sobre `catalog_base.usearch` y `catalog_delta.usearch`.

## Consecuencias

- Peso estimado en disco para ~114k vectores: ~27–29 MB (`~18–21 MB` `.gz`), RSS en RAM ~8–15 MB gracias a `mmap`.
- Requiere que `cards.id` en `prices.sqlite` sea inmutable entre corridas diarias (ver ADR-006).
