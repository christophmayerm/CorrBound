import duckdb
import os
from corrbound.config.paths import CorrBoundPaths

DATA_DIR = CorrBoundPaths.DATA_DIR
OUTPUT_DIR = CorrBoundPaths.OUTPUT_DIR

try:
    if os.environ.get("BENCHMARK") is not None:
        if os.environ.get("BENCHMARK") == "joblight":
            import corrbound.tensor.db_joblight as db
        elif os.environ.get("BENCHMARK") == "stats":
            import corrbound.tensor.db_stats as db
except:
    print("No benchmark selected")
    raise ValueError("No benchmark selected")

import numpy as np
import pandas as pd 
import pickle
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import svds
import copy
from tqdm import tqdm
from itertools import combinations
import time

def contains_colons(string):
    try:
        if ":" in str(string):
            return True
    except:
        return False


def prepare_tensor_decompositions_svd(benchmark: str):
        
    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
        mcv_directory = DATA_DIR / "datasets/mcvs/mcv_joblight"
        db_path = DATA_DIR / "duckdb/joblight_duckdb.db"
    else:
        import corrbound.tensor.db_stats as db
        mcv_directory = DATA_DIR / "datasets/mcvs/mcv_stats"
        db_path = DATA_DIR / "duckdb/stats_duckdb.db"

    con = duckdb.connect(db_path)
    
    mcv_hist_files = os.listdir(mcv_directory)
    
    mcv_hist_files = [f for f in mcv_hist_files if f.endswith(".csv")]
    files_mcv = [f for f in mcv_hist_files if "mcv" in f]
    print(files_mcv)
    files_hist = [f for f in mcv_hist_files if "histogram" in f]

    if os.environ.get("BENCHMARK") == "joblight":
        join_vars = ["movie_id"]
    elif os.environ.get("BENCHMARK") == "stats":
        join_vars = ["users_id", "posts_id"]
    else:
        raise ValueError("No benchmark selected")

    dict_vectors = {}

    for join_var in join_vars:
        X  = []
        map_mcv_to_rows = {}
        map_unconstrained_relation = {}
        relations = list(db.join_variables[join_var].keys())
        counter = 0
        domain_size_join_variable = db.domain_sizes_join_variables[join_var][2]
        offset_domain_size_join_variable = db.shift_domain_variables[join_var]
        
        for relation in db.relations_data_vars.keys():
            if relation.lower() not in db.join_variables[join_var].keys():
                continue
            data_vars = db.relations_data_vars[relation]
            for data_var in data_vars:
                file_name = f"{mcv_directory}/{benchmark}_{relation}_{data_var}.csv"
                data_var = data_var.replace("_mcv", "").replace("_histogram", "")

                join_attributes = db.join_variables[join_var][relation.lower()]
                
                print("Processing file: ", file_name)
                for join_attribute in join_attributes:
                    
                    if file_name.split("/")[-1] in files_mcv:
                        df = pd.read_csv(file_name)
                        for index, row in df.iterrows():
                            bucket_mcv_id = row["mcv_id"]
                            value = row["value"]
                            vector = db.get_degree_vector_relation_mcv(
                                con, 
                                relation, 
                                join_attribute, 
                                data_var, 
                                value,
                                domain_size_join_variable,
                                offset_domain_size_join_variable
                                )
                            vector = csr_matrix(vector)
                            X.append(vector)
                            map_mcv_to_rows[(relation.lower(), join_attribute.lower(), data_var.lower(), int(bucket_mcv_id), True)] = counter
                            if np.isnan(value):
                                map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                            counter += 1
                        
                    else:
                        df = pd.read_csv(file_name)
                        for index, row in df.iterrows():
                            bucket_mcv_id = row["bucket_id"]
                            lower = row["lower_bound"]
                            upper = row["upper_bound"]
                            string = contains_colons(lower) or contains_colons(upper)
                            
                            if pd.isna(lower) and pd.isna(upper):
                                unbounded = True
                            else:
                                unbounded = False
                            vector = db.get_degree_vector_relation_histogram_bucket(
                                con, 
                                relation, 
                                join_attribute, 
                                data_var, 
                                lower,
                                upper,
                                domain_size_join_variable,
                                offset_domain_size_join_variable,
                                string=string,
                                unbounded=unbounded
                                )
                            vector = csr_matrix(vector)
                            X.append(vector)
                            map_mcv_to_rows[(relation.lower(), join_attribute.lower(), data_var.lower(), int(bucket_mcv_id), False)] = counter
                            if unbounded:
                                map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                            counter += 1
        
        dict_vectors[join_var] = {
            #"vectors": X, 
            "X": vstack(X),
            "map_mcv_to_rows": map_mcv_to_rows, 
            "map_unconstrained_relation": map_unconstrained_relation}

    # runs 2 minutes
    # iterate over join_vars
    for join_var in join_vars:
        X_sparse_uid = csr_matrix(dict_vectors[join_var]["X"])
        XXT = X_sparse_uid @ X_sparse_uid.T
        U, S, V = svds(XXT, k=1500)
        X_hat_uid = U @ np.diag(np.sqrt(S))
        dict_vectors[join_var]["X_hat"] = X_hat_uid.astype(np.float32)
        
        try:
            del dict_vectors[join_var]["X"]
        except:
            pass
    
    output_dir = OUTPUT_DIR / "tensor_objs"
    pickle.dump(dict_vectors, open(output_dir / f"dict_vectors_two_way_join_{benchmark}.pkl", "wb"))