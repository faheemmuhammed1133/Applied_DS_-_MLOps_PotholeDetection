# Phase 1: RDD2022 India data audit

The labeled India training subset already available on this machine was used as read-only input. The newly prepared YOLO data lives under `dataset/processed/rdd2022_india/`; the 7,706 prepared image files are local copies so the application and Docker can run without mounting an external sibling folder.

| Audit item | Result |
| --- | ---: |
| Images | 7,706 |
| VOC XML annotations | 7,706 |
| Valid image/XML pairs | 7,706 |
| Image resolution | 720 × 720 (all images) |
| Unmatched images | 0 |
| Valid D40 pothole boxes | 3,187 |

The XMLs also contain other road damage labels. The prepared detector maps D40 to the single YOLO class `pothole`; other classes are excluded from its labels. Validly annotated images without a D40 box are kept as negative examples.

## Prepared split

The split uses contiguous numeric filename blocks with seed 42 and a block size of 500. This keeps nearby IDs in the same split as a leakage-reduction heuristic. It approximates the requested 70/20/10 proportions; exact grouping may not reflect camera capture sessions because session IDs are not provided in this archive.

| Split | Images | D40 boxes | Filename groups |
| --- | ---: | ---: | ---: |
| Train | 5,334 | 2,238 | 14 |
| Validation | 1,572 | 669 | 4 |
| Test | 800 | 280 | 2 |

## Scope and limitations

- This is the India subset, not the complete six-country RDD2022 collection.
- Metadata such as traffic volume, rainfall, and road age is not supplied by the image annotations and has not been inferred here.
- Bounding boxes describe visible image regions; they do not measure physical pothole depth or road safety.
- The generated test split is a local holdout from labeled training data. It is separate from the archive's unlabeled benchmark images.

The machine-readable audit and split summary are in `dataset/processed/rdd2022_india/preparation_report.json`.
