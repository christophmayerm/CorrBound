
import sys
import time
import sys
import os
# add parent directory to sys path
# add src directory to the sys path
src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src')
sys.path.append(src_path)

import corrbound.cyclic.LPBuilder as LPB
import corrbound.cyclic.StatsGenerator as SG
from corrbound.cyclic.utility import schema
from corrbound.cyclic.utility import create_db
from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.config.paths import CorrBoundPaths

RUN_UNDIRECTED = True
# use flow bound, otherwise, runtime is too long
USE_FLOW_BOUND = False
 
result_log = f'{CorrBoundPaths.RESULTS_DIR}/accuracy_cyclic/dblp_undirected_8_inter_intra_4.log'
dataset = 'dblp'
query_sizes = [8]


def run_experiments(
    query_sizes:list=[8],
    datasets:list=['dblp'],
    result_log:str=f'{CorrBoundPaths.RESULTS_DIR}/accuracy_cyclic/dblp_undirected_8.log',
    use_flow_bound:bool=True):      
    
    for dataset in datasets:
        if RUN_UNDIRECTED:
            # create db_undirected
            create_db([dataset], 
                        db_name="db_undirected",
                        directed=False)
            statsGen = SG.StatsGenerator(schema, db_path="db_undirected")
            
        else:
            create_db([dataset], 
                        db_name="db",
                        directed=True)
            statsGen = SG.StatsGenerator(schema, db_path="db")
        
        for i in range(6):
            statsGen.get_stats(dataset)
            
        # list directories in the dataset directory
        query_files = os.listdir(f'{CorrBoundPaths.WORKLOADS_DIR}/subgraph_matching/{dataset}')
        query_files = [query_file for query_file in query_files if query_file.endswith('.sql')]
        
        query_sizes_patter = [f'_{query_size}_' for query_size in query_sizes]
        # check if the query file contains the query size
        query_files = [query_file for query_file in query_files if any(query_size_pattern in query_file for query_size_pattern in query_sizes_patter)]
        
        number_of_queries = len(query_files)
        counter = 1
        for file in query_files:
            
            query = open(f'{CorrBoundPaths.WORKLOADS_DIR}/subgraph_matching/{dataset}/{file}', 'r').read()
            
            lpBuilder = LPB.LPBuilder(
                dataset,
                query,
                statistics=statsGen.statistics)
            
            if use_flow_bound:
                start_time = time.time()
                estimate = lpBuilder.build_and_solve_flow_bound()
                end_time = time.time()
                # print query name and estimate to result_log
                estimate = 2**estimate
                with open(result_log, 'a') as f:
                    f.write(f'{file.replace(".sql", "")}, {estimate}, {end_time-start_time}\n')
            else:
                print("Start building LP")
                lpBuilder.build()
                print("Solving LP")
                objective_value = lpBuilder.solve()
                # export LP to file
                # lpBuilder.export_lp(f'{CorrBoundPaths.OUTPUT_DIR}/lp_files/undirected/{file.replace(".sql", ".lp")}')
                print(objective_value)
                estimate = 2**objective_value
                # print query name and estimate to result_log
                with open(result_log, 'a') as f:
                    f.write(f'{file.replace(".sql", "")}, {estimate}\n')
                    
                print(f'{file} - {estimate} - {counter}/{number_of_queries}')
                
            counter += 1
                        

if __name__ == '__main__':
    run_experiments(
        query_sizes=query_sizes, 
        datasets=[dataset], 
        result_log=result_log, 
        use_flow_bound=USE_FLOW_BOUND)