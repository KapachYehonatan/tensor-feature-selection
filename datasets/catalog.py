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
