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
# The ASAP-MAC cohorts: most samples have zeros for species that are present, because the source gave HUMAnN the species of another
# sample (research log, 2026-12-30). Labels are right, results with the real labels are not reliable. Not used from E29 on.
WRONG_ZEROS = ("JoS_2022", "WallenZD_2022", "BoktorJC_2023", "NishiwakiH_2024", "DuruIC_2024")
# E23 (power, leaving one cohort out): cohorts of one disease with n >= 100 and >= 40 per class. Those with fewer than
# 1,000 BH discoveries are dropped by the experiment. FengQ_2015 and the last four exports are used in E23 only.
POWER_COHORTS = {
    "Parkinson": ("WallenZD_2022", "NishiwakiH_2024", "JoS_2022", "DuruIC_2024"),
    "Colorectal cancer": ("YachidaS_2019", "YuJ_2015", "WirbelJ_2018", "ZellerG_2014", "FengQ_2015", "VogtmannE_2016"),
}
