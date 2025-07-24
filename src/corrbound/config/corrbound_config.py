class CorrBoundConfig:

    def __init__(
        self,
        benchmark_name: str,
        dot_product_enabled: bool = False,
        sketch_stats_enabled: bool = False,
        num_mcvs: int = 5000,
        num_buckets: int = 128,
        p_max: int = 10,
        include_l0: bool = True,
        include_l_inf: bool = True,
        dot_product_num_tables: int = 3,
        dot_product_self_join: bool = False,
        dot_product_pred_type: str = "min",
        dot_product_pred_computation: str = "exact",
        result_dir: str = "accuracy_acyclic",
        num_estimates: int = 10,
        bins: int = 1024,
        sketch_num_mcvs: int = 200,
        sketch_num_buckets: int = 256,
        sketch_num_heavy_hitters: int = 200,
        uci_sketch_enabled: bool = False,
        uci_sketch_bin_number: int = 2048,
        uci_sketch_num_tables: int = 3,
        tensor_enabled: bool = False,
        whole_relation_range_id: int = 332,
        join_corr_norms_enabled: bool = False,
    ):

        # dot product and sketch stats are mutually exclusive
        assert not (dot_product_enabled and sketch_stats_enabled), "dot product and sketch stats are mutually exclusive"

        self.benchmark_name: str = benchmark_name
        self.num_mcvs: int = num_mcvs
        self.num_buckets: int = num_buckets
        self.p_min: int = 1
        self.p_max: int = p_max
        self.include_l0: bool = include_l0
        self.include_l_inf: bool = include_l_inf

        # dot product related
        self.dot_product_enabled: bool = dot_product_enabled
        self.dot_product_num_tables: int = dot_product_num_tables
        self.dot_product_self_join: bool = dot_product_self_join
        self.dot_product_pred_type: str = dot_product_pred_type  # "min" or "all"
        self.dot_product_pred_computation: str = dot_product_pred_computation  # "exact" or "precomp"

        # sketch stats related
        self.sketch_stats_enabled: bool = sketch_stats_enabled
        self.num_estimates: int = num_estimates  # control the confidence
        self.bins: int = bins  # control the variance
        self.sketch_num_mcvs: int = sketch_num_mcvs
        self.sketch_num_buckets: int = sketch_num_buckets
        self.sketch_num_heavy_hitters: int = sketch_num_heavy_hitters

        self.result_dir: str = result_dir

        # uci sketch related
        self.uci_sketch_enabled: bool = uci_sketch_enabled
        self.uci_sketch_bin_number: int = uci_sketch_bin_number
        self.uci_sketch_num_tables: int = uci_sketch_num_tables

        # tensor related
        self.tensor_enabled: bool = tensor_enabled
        self.whole_relation_range_id: int = whole_relation_range_id

        # join corr norms related
        self.join_corr_norms_enabled: bool = join_corr_norms_enabled
