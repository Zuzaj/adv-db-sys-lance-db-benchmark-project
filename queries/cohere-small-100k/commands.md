# cohere-small-100k (dimension 768)

```bash
db exec 1 data/cohere-small-100k/test.csv data/cohere-small-100k/ground_truth.csv
db exec 2 queries/cohere-small-100k/vector.csv 10
db exec 3 queries/cohere-small-100k/set.csv 10
db exec 4 queries/cohere-small-100k/set.csv 20
db exec 5 queries/cohere-small-100k/vector.csv 0.199765
db exec 6 queries/cohere-small-100k/set.csv 0.114567
db exec 7 queries/cohere-small-100k/vector.csv 0.194116 0.201006
db exec 8 queries/cohere-small-100k/set.csv 0.114567
db exec 9 queries/cohere-small-100k/pair.csv
db exec 10 100 109
db exec 11 100 queries/cohere-small-100k/vector.csv 200
db exec 12 queries/cohere-small-100k/set.csv 10
```

Expected results that follow from `ground_truth.csv` (cosine distance, inclusive):

- query 5: 50 vectors
- query 6: counts [0, 0, 30, 27, 0] (smallest gap between the radius and a neighbor distance: 1.19e-04)
- query 7: 40 vectors
