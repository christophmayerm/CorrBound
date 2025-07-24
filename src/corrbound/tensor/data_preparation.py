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
    

def tensor_decomp_greedy(dict_vectors, R=15000):
    
    join_vars = list(dict_vectors.keys())
    
    dict_vectors_copy = copy.deepcopy(dict_vectors)
    
    for join_var in join_vars:
        
        print("Processing join variable: ", join_var)
        
        matrices = []
        for k, v in dict_vectors[join_var].items():
            matrices.append(v["X"])
            
        col_sums = np.zeros((len(matrices), matrices[0].shape[1]))

        for i in range(len(matrices)):
            col_sums[i] = matrices[i].sum(axis=0)

        combs_6 = list(combinations(range(len(matrices)), 6))
        combs_5 = list(combinations(range(len(matrices)), 5))
        combs_4 = list(combinations(range(len(matrices)), 4))
        combs_3 = list(combinations(range(len(matrices)), 3))

        combs = [combs_6, combs_5, combs_4, combs_3]

        col_weights = np.zeros(matrices[0].shape[1])

        for comb in combs:
            for c in comb:
                row_idx = list(c)
                col_weights += col_sums[row_idx, :].prod(axis=0)
        
        
        # 1. collect all relations for join_var
        relation_matrices = []
        relation_keys = dict_vectors_copy[join_var].keys()
        
        for relation_key in relation_keys:
            relation_matrices.append(dict_vectors_copy[join_var][relation_key]["X"])
        
        idxs = np.argsort(col_weights)[::-1].astype(int)
        idxs_include = idxs[:int(R)]
        idxs_exclude = idxs[int(R):]
        
        # truncation
        for relation_key in relation_keys:
            dict_vectors_copy[join_var][relation_key]["X_hat"] = csr_matrix(dict_vectors_copy[join_var][relation_key]["X"][:, idxs_include])
        
        # upper bound
        for relation_key in relation_keys:
            # add l3 norm
            X_hat_supplement_3 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/3)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_3"] = csr_matrix(X_hat_supplement_3)
            
            # add l4 norm
            X_hat_supplement_4 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/4)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_4"] = csr_matrix(X_hat_supplement_4)
            
            # add l5 norm
            X_hat_supplement_5 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/5)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_5"] = csr_matrix(X_hat_supplement_5)
        
    return dict_vectors_copy, col_weights, matrices

def prepare_tensor_decompositions(Rs: list[int], benchmark: str):
    
    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db

    if os.environ.get("BENCHMARK") is not None:
        if os.environ.get("BENCHMARK") == "joblight":
            mcv_directory = DATA_DIR / "datasets/mcvs/mcv_joblight"
            db_path = DATA_DIR / "duckdb/joblight_duckdb.db"
        else:
            mcv_directory = DATA_DIR / "datasets/mcvs/mcv_stats"
            db_path = DATA_DIR / "duckdb/stats_duckdb.db"
    else:
        raise ValueError("No benchmark selected")
    
    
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
    start_time = time.time()
    for join_var in join_vars:
        dict_vectors[join_var] = {}
        relations = list(db.join_variables[join_var].keys())
        domain_size_join_variable = db.domain_sizes_join_variables[join_var][2]
        offset_domain_size_join_variable = db.shift_domain_variables[join_var]
        
        for relation in relations: 
            join_attributes = db.join_variables[join_var][relation]

            for join_attribute in join_attributes:
                # matrices are stored on this level
                # (relation, join_attribute)
                X  = []
                map_mcv_to_rows = {}
                map_unconstrained_relation = {}
                counter = 0
                
                dict_vectors[join_var][(relation.lower(), join_attribute.lower())] = {}
                
                for r in db.relations_data_vars.keys():

                    if r.lower() != relation.lower():
                        continue
                    
                    for data_var in db.relations_data_vars[r]:
                        
                        file_name = f"{mcv_directory}/{benchmark}_{r}_{data_var}.csv"
                        data_var = data_var.replace("_mcv", "").replace("_histogram", "")
                        print(file_name)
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
                                
                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), True)] = counter
                                if np.isnan(value):
                                    map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                                
                                vector = csr_matrix(vector)
                                X.append(vector)
                                counter += 1
                                
                        elif file_name.split("/")[-1] in files_hist:
                            if r.lower() != relation.lower():
                                continue
                                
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
                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), False)] = counter
                                if unbounded:
                                    map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                                counter += 1

                dict_vectors[join_var][(relation.lower(), join_attribute.lower())] = {
                    "vectors": X, 
                    "X": vstack(X),
                    "map_mcv_to_rows": map_mcv_to_rows, 
                    "map_unconstrained_relation": map_unconstrained_relation}
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    con.close()
        
    output_dir = OUTPUT_DIR / "tensor_objs"
        
    for R in Rs:
        start_time = time.time()
        dict_vectors_reduced, col_weights, matrices = tensor_decomp_greedy(dict_vectors, R)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
        # delete X and vectors
        for join_var in dict_vectors_reduced.keys():
            for relation_key in dict_vectors_reduced[join_var].keys():
                try:
                    del dict_vectors_reduced[join_var][relation_key]["X"]
                    del dict_vectors_reduced[join_var][relation_key]["vectors"]
                except:
                    pass
                
                max_value = dict_vectors_reduced[join_var][relation_key]["X_hat"].max()
                if max_value < 65535:
                    print(f"Converting {relation_key} to uint16")
                    dict_vectors_reduced[join_var][relation_key]["X_hat"] = dict_vectors_reduced[join_var][relation_key]["X_hat"].astype(np.uint16)
                else:
                    print("Max value for", relation_key, "is", max_value+ ". No compression.")            

        # save as pickle dict_vectors_k_way_join_{benchmark}_{R}.pkl
        file_name = f"dict_vectors_k_way_join_{benchmark}_{R}.pkl"
        pickle.dump(dict_vectors_reduced, open(output_dir / file_name, "wb"))