"""Dataset names belong to experiment definitions, not scientific kernels."""
ORIGINAL_DATASETS = (
    "HMP_2019_ibdmdb_unique", "QinJ_2012", "JieZ_2017", "LiJ_2017",
    "NielsenHB_2014_unique", "RubelMA_2020", "WirbelJ_2018", "ZhuF_2020",
)
NEW_DATASETS = (
    "KarlssonFH_2013", "JoS_2022", "NagySzakalD_2017", "FengQ_2015",
    "YeZ_2018", "QinN_2014", "YachidaS_2019", "MetaCardis_2020_a",
)
REAL_DATASETS = ORIGINAL_DATASETS + NEW_DATASETS
# Prepared 2026-12-07 (research log, "Cohort set"); not yet used by any experiment
ADDED_DATASETS = ("WallenZD_2022", "BoktorJC_2023", "NishiwakiH_2024", "MetaCardis_2020_a_IHD")
# The cohort set from 2026-12-07 (research log, "Cohort set"): n >= about 150 (WirbelJ_2018, 125, by exception) plus
# the four added cohorts. Experiments from E17 on use it; REAL_DATASETS stays for E1-E16.
DROPPED_DATASETS = ("YeZ_2018", "KarlssonFH_2013", "NagySzakalD_2017", "FengQ_2015", "HMP_2019_ibdmdb_unique")
COHORTS = tuple(name for name in REAL_DATASETS if name not in DROPPED_DATASETS) + ADDED_DATASETS
