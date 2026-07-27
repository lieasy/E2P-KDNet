# Data

Raw signals and processed arrays are intentionally excluded from the repository.

Expected layout:

```text
data/
├── raw/
│   ├── physionet2016/
│   │   └── training-a/
│   ├── HFrEF_5_folds/
│   └── HFrEF_community_scenario_test_set/
└── processed/
```

PhysioNet/CinC 2016 should be obtained from its official distribution and used
under the dataset's license. The HFrEF cohort is not redistributed by this
repository; access must follow the cohort's data-governance requirements.
