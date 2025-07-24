import os
import sys

# add parent directory to the sys path
src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src')
sys.path.append(src_path)

from corrbound.acyclic.config import config

from storage.lpbound_data import CombinedLPBoundData
from storage.construct_lpbound_relation_data import create_lpbound_data_object
from storage.construct_pred_rel_data import create_pred_rel_data_object


def create_combined_lpbound_data(benchmark):
    # create the LPBoundRelationData object
    lpbound_relation_data = create_lpbound_data_object(benchmark)

    # create the PredRelData object
    mcvs_data, ranges_data, mcvs_idx_maps, ranges_idx_maps = create_pred_rel_data_object(benchmark)

    # create the CombinedLPBoundData object
    lpbound_data = CombinedLPBoundData(benchmark)
    lpbound_data.vanilla_data = lpbound_relation_data
    lpbound_data.mcvs_data = mcvs_data
    lpbound_data.ranges_data = ranges_data
    lpbound_data.mcvs_idx_maps = mcvs_idx_maps
    lpbound_data.ranges_idx_maps = ranges_idx_maps

    # obj
    obj_path = f"{config.OUTPUT_DIR}/lpbound_objs"
    if not os.path.exists(obj_path):
        os.makedirs(obj_path)
    lpbound_data.save_to_pickle(f"{obj_path}/{benchmark}_lpbound_data.pkl")

    print(f"Total memory usage: {lpbound_data.get_total_memory_usage()} bytes")
    print(f"Saved LPBoundData to {benchmark}_lpbound_data.pkl")
    # measure .pkl file size
    print(
        f"Size of {benchmark}_lpbound_data.pkl: {os.path.getsize(f'{obj_path}/{benchmark}_lpbound_data.pkl') / 1024 / 1024} MB"
    )

    return lpbound_data


if __name__ == "__main__":
    for benchmark in ["joblight", "jobrange", "stats", "jobjoin"]:
        print(f"\n=== Creating combined LPBound data for {benchmark} ===\n")
        lpbound_data = create_combined_lpbound_data(benchmark)
