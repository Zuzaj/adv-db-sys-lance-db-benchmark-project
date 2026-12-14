# nytimes-256-angular (dimension 256)

```bash
db exec 1 data/nytimes-256-angular/test.csv data/nytimes-256-angular/ground_truth.csv
db exec 2 queries/nytimes-256-angular/vector.csv 10
db exec 3 queries/nytimes-256-angular/set.csv 10
db exec 4 queries/nytimes-256-angular/set.csv 20
db exec 5 queries/nytimes-256-angular/vector.csv 0.761064
db exec 6 queries/nytimes-256-angular/set.csv 0.518169
db exec 7 queries/nytimes-256-angular/vector.csv 0.741787 0.763657
db exec 8 queries/nytimes-256-angular/set.csv 0.518169
db exec 9 queries/nytimes-256-angular/pair.csv
db exec 10 100 109
db exec 11 100 queries/nytimes-256-angular/vector.csv 200
db exec 12 queries/nytimes-256-angular/set.csv 10
```

Expected results that follow from `ground_truth.csv` (cosine distance, inclusive):

- query 5: 50 vectors
- query 6: counts [6, 30, 0, 9, 3] (smallest gap between the radius and a neighbor distance: 1.60e-05)
- query 7: 40 vectors
