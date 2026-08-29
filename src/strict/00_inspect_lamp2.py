from datasets import load_dataset

candidates = [
    ("LaMP-Benchmark/LaMP", "LaMP_2"),
    ("LaMP-Benchmark/LaMP", "LaMP-2"),
    ("alireza7/LaMP", "LaMP_2"),
    ("alireza7/LaMP", "LaMP-2"),
]

for name, config in candidates:
    print("=" * 80)
    print("Trying:", name, config)
    try:
        ds = load_dataset(name, config)
        print(ds)
        for split in ds.keys():
            print("Split:", split)
            print(ds[split][0])
            break
    except Exception as e:
        print("Failed:", repr(e))
