# ccnews-nomic-768-normalized (dimension 768)

```bash
db exec 1 data/ccnews-nomic-768-normalized/test.csv data/ccnews-nomic-768-normalized/ground_truth.csv
db exec 2 queries/ccnews-nomic-768-normalized/vector.csv 10
db exec 3 queries/ccnews-nomic-768-normalized/set.csv 10
db exec 4 queries/ccnews-nomic-768-normalized/set.csv 20
db exec 5 queries/ccnews-nomic-768-normalized/vector.csv 0.22117
db exec 6 queries/ccnews-nomic-768-normalized/set.csv 0.129391
db exec 7 queries/ccnews-nomic-768-normalized/vector.csv 0.210198 0.222884
db exec 8 queries/ccnews-nomic-768-normalized/set.csv 0.129391
db exec 9 queries/ccnews-nomic-768-normalized/pair.csv
db exec 10 100 109
db exec 11 100 queries/ccnews-nomic-768-normalized/vector.csv 200
db exec 12 queries/ccnews-nomic-768-normalized/set.csv 10
```

Expected results that follow from `ground_truth.csv` (cosine distance, inclusive):

- query 5: 51 vectors
- query 6: counts [0, 0, 30, 3, 0] (smallest gap between the radius and a neighbor distance: 3.81e-04)
- query 7: 40 vectors
