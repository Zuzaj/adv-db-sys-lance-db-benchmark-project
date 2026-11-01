# Dataset check: glove-200-cosine

## Attributes
- dimension: np.int64(200)
- distance: 'cosine'
- point_type: 'float'

## Datasets
- avg_distances: shape=(1000,) dtype=float64
- distances: shape=(1000, 100) dtype=float64
- neighbors: shape=(1000, 100) dtype=int64
- test: shape=(1000, 200) dtype=float32
- train: shape=(1192514, 200) dtype=float32

## Vector norms
- train: min=0.0280 mean=6.1695 max=16.6471
- test: min=1.8888 mean=6.1715 max=11.0857

## neighbors ids
- all ids within 0 <= id < n_train (1192514): True
- share of ids per 10% bin of the id range: 10.0%, 9.8%, 10.0%, 10.0%, 10.0%, 10.1%, 10.1%, 10.0%, 10.1%, 9.9%
- distinct ids used: 89291
