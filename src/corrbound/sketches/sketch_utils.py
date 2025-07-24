from collections import defaultdict
import json
import pickle
import pandas as pd

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.utils.types import JoinSketchId
from corrbound.config.benchmark_schema import BenchmarkSchema
from corrbound.config.paths import CorrBoundPaths
from corrbound.sketches.relation_sketch import RelationSketch
from corrbound.sketches.mcvs import MCVs
from corrbound.sketches.equi_width_histogram import EquiWidthBucketHistogram


def load_sketches(benchmark_schema: BenchmarkSchema, hash_id: str) -> dict[JoinSketchId, RelationSketch]:
    """
    Load the sketches from disk.
    """
    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_{hash_id}_joins.pkl", "rb") as f:
        sketches: dict[JoinSketchId, RelationSketch] = pickle.load(f)
    return sketches


def load_mcvs(benchmark_schema: BenchmarkSchema) -> dict[str, dict[str, MCVs]]:
    """
    Load the MCVs from disk.
    """
    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_mcvs.pkl", "rb") as f:
        mcvs: dict[str, dict[str, MCVs]] = pickle.load(f)
    return mcvs


def load_histograms(benchmark_schema: BenchmarkSchema) -> dict[str, dict[str, EquiWidthBucketHistogram]]:
    """
    Load the histograms from disk.
    """
    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_histograms.pkl", "rb") as f:
        histograms: dict[str, dict[str, EquiWidthBucketHistogram]] = pickle.load(f)
    return histograms


def save_sketch_memory_usage(benchmark_schema: BenchmarkSchema, sketches: list[RelationSketch]):
    """
    Save the sketch memory usage to disk.
    """
    memory_usage: dict[str, int] = defaultdict(int)
    for sketch in sketches:
        sketch_memory_usage = sketch.memory_usage_bytes()
        memory_usage["current"] += sketch_memory_usage["current"]
        memory_usage["smallest"] += sketch_memory_usage["smallest"]
        memory_usage["adaptive"] += sketch_memory_usage["adaptive"]
        memory_usage["all_int32"] += sketch_memory_usage["all_int32"]
        memory_usage["with_sparse"] += sketch_memory_usage["with_sparse"]
        memory_usage["with_subbyte"] += sketch_memory_usage["with_subbyte"]

    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_sketch_memory_usage.json", "w") as f:
        json.dump(memory_usage, f)


def save_sketches(benchmark_schema: BenchmarkSchema, sketches: dict[JoinSketchId, RelationSketch], hash_id: str):
    """
    Save the sketches to disk using pickle.
    """
    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_{hash_id}_joins.pkl", "wb") as f:
        pickle.dump(sketches, f)


def save_mcvs(benchmark_schema: BenchmarkSchema, mcvs: dict[str, dict[str, MCVs]]):
    """
    Save the MCVs to disk using pickle.
    """
    # for relation, relation_mcvs in mcvs.items():
    #     for attribute, mcvs in relation_mcvs.items():
    #         print(relation, attribute, mcvs.to_json())

    mcvs_json = {}
    for relation, relation_mcvs in mcvs.items():
        mcvs_json[relation] = {}
        for attribute, mcvs in relation_mcvs.items():
            mcvs_json[relation][attribute] = mcvs.to_json()

    print(mcvs_json)
    # Convert to JSON using pandas
    json_str = pd.Series([mcvs_json]).to_json(orient="values")[1:-1]

    # dump to json with
    # relation -> attribute -> mcv
    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_mcvs.json", "w") as f:
        f.write(json_str)

    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_mcvs.pkl", "wb") as f:
        pickle.dump(mcvs, f)


def save_histograms(benchmark_schema: BenchmarkSchema, histograms: dict[str, dict[str, EquiWidthBucketHistogram]]):
    """
    Save the histograms to disk using pickle.
    """

    histograms_json = {}
    for relation, relation_histograms in histograms.items():
        histograms_json[relation] = {}
        for attribute, histogram in relation_histograms.items():
            histograms_json[relation][attribute] = histogram.to_json()

    # Convert to JSON using pandas
    json_str = pd.Series([histograms_json]).to_json(orient="values")[1:-1]

    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_histograms.json", "w") as f:
        f.write(json_str)

    with open(f"{CorrBoundPaths.SKETCHES_DIR}/{benchmark_schema['name']}_histograms.pkl", "wb") as f:
        pickle.dump(histograms, f)
