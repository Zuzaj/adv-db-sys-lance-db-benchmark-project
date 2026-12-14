# glove-200-angular (dimension 200)

```bash
db exec 1 data/glove-200-angular/test.csv data/glove-200-angular/ground_truth.csv
db exec 2 queries/glove-200-angular/vector.csv 10
db exec 3 queries/glove-200-angular/set.csv 10
db exec 4 queries/glove-200-angular/set.csv 20
db exec 5 queries/glove-200-angular/vector.csv 0.640157
db exec 6 queries/glove-200-angular/set.csv 0.592529
db exec 7 queries/glove-200-angular/vector.csv 0.626417 0.64316
db exec 8 queries/glove-200-angular/set.csv 0.592529
db exec 9 queries/glove-200-angular/pair.csv
db exec 10 100 109
db exec 11 100 queries/glove-200-angular/vector.csv 200
db exec 12 queries/glove-200-angular/set.csv 10
```

Expected results that follow from `ground_truth.csv` (cosine distance, inclusive):

- query 5: 50 vectors
- query 6: counts [30, 16, 10, 23, 0] (smallest gap between the radius and a neighbor distance: 7.21e-06)
- query 7: 40 vectors
