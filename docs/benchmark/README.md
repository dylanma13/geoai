# Geolocation benchmark

Open [results.html](results.html) from a local checkout for interactive distance thresholds and the contributor breakdown. The [protocol](protocol.json) and JSON files in this directory describe the saved Step 21 runs. They retain the hashes of the code and inputs used at evaluation time, before the repository cleanup.

| Sample | Camera sequences | Compass | Meridian | Paired change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Test 00](test00/report.json) | 4,096 | 4,286.16 | 4,302.82 | +16.66 | −3.18 to +34.92 |
| [Test 04 subset](test04/report.json) | 320 | 4,246.12 | 4,281.38 | +35.26 | −33.58 to +106.08 |

Each image contributes `5000 × exp(−distance_km / 1492.7)` points. The table shows the arithmetic mean. The paired comparison resamples camera sequences, keeping both methods' predictions for a sequence together. Both intervals include zero. Earlier experiments used Test 00 repeatedly, so it is useful for regression checks and provides limited evidence about unseen sources.

## Where errors grow

On Test 00, Meridian was within 25 km on 1,546 images. It missed by more than 2,500 km on 235 images. The median of 41.71 km hides that long tail.

A second check groups queries by whether the contributor also appears in the reference bank. The [contributor summary](test00/contributors.json) excludes two photos with missing contributor IDs from this split and retains them in the overall metrics.

| Contributor in reference set | Photos | Meridian median error | Within 200 km |
| --- | ---: | ---: | ---: |
| Yes | 3,591 | 37.68 km | 79.39% |
| No | 503 | 142.99 km | 53.88% |

This comparison cannot isolate photographer effects from differences in geography, camera type or scene selection. For a new evaluation, reserve both regions and contributors before fitting any ranker.

Deep scan was measured separately on the 320-image Test 04 subset. It scored 4,269.54. It remains optional because the extra computation did not improve mean GeoScore over Meridian on that subset.
