# Label Debug Report

## Row Counts

- event_windows rows: 2470
- ml_dataset rows: 2736
- ml_dataset_full rows: 2470
- ml_dataset_binary rows: 2210
- price_data rows: 237683

## Label Distribution

- `label_1d`: missing
- `label_3d` `0`: 1502
- `label_3d` `1`: 968
- `label_5d`: missing
- `label_1d_binary` `0`: 1074
- `label_1d_binary` `1`: 873
- `label_1d_binary` `neutral`: 523
- `label_3d_binary` `0`: 1242
- `label_3d_binary` `1`: 968
- `label_3d_binary` `neutral`: 260
- `label_5d_binary` `0`: 1312
- `label_5d_binary` `1`: 901
- `label_5d_binary` `neutral`: 232
- `label_5d_binary` `nan`: 25

## Return Distribution

- `post_return_1d`: {'count': 2470, 'min': -0.2365699032365699, 'median': 0.0, 'max': 0.1499071951086361}
- `post_return_3d`: {'count': 2470, 'min': -0.3244760479041916, 'median': -0.00136198687420795, 'max': 0.4968197879858658}
- `post_return_5d`: {'count': 2445, 'min': -0.2365269461077844, 'median': -0.0028228652081861, 'max': 0.9505300353356892}
- `recomputed_stock_return_3d`: {'count': 2470, 'min': -0.3244760479041916, 'median': -0.001361986874208021, 'max': 0.4968197879858658}

## Close Price Checks

- `close_a`: {'count': 2470, 'min': 0.06, 'median': 30.9, 'max': 294.25}
- `close_a_plus_1`: {'count': 2470, 'min': 0.06, 'median': 31.14, 'max': 291.33}
- `close_a_plus_3`: {'count': 2470, 'min': 0.06, 'median': 31.2, 'max': 285.3}
- `close_a_plus_5`: {'count': 2445, 'min': 0.06, 'median': 31.0, 'max': 278.27}
- `post_return_3d`: {'count': 2470, 'min': -0.3244760479041916, 'median': -0.00136198687420795, 'max': 0.4968197879858658}
- rows close_a_plus_3 > close_a: 968
- rows close_a_plus_3 < close_a: 1242
- rows close_a_plus_3 == close_a: 260

## Diagnosis
