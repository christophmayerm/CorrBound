import os
import sys

# add parent directory to the sys path
src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src')
sys.path.append(src_path)

from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.acyclic.corrbound import build_corrbound_statistics


def build_experiment(experiment: str):
    corrbound_config = CorrBoundConfig(
        benchmark_name=experiment,
        num_mcvs=5000,
        num_buckets=128,
        p_max=1,
        include_l_inf=False,
        include_l0=False,
    )
    _ = build_corrbound_statistics(corrbound_config)


def build_all_benchmarks():
    for benchmark in ["joblight", "stats", "jobrange", "jobjoin"]:
        # for benchmark in ["stats"]:
        print(f"Buidling statistics for {benchmark} benchmark")
        build_experiment(benchmark)
        print("Done\n\n")


if __name__ == "__main__":

    build_all_benchmarks()
