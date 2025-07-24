import subprocess
import os

run_full_lattice = False

def run_corrbound_full_lattice(n_runs=10, benchmark="joblight", n_queries=70, query_ids_skip=None, parallel_full_lattice=0):
    # Convert query_ids_skip to string format
    if query_ids_skip is None:
        query_ids_skip = []
    skip_ids_str = ",".join(map(str, query_ids_skip))
    
    # Construct the command
    cmd = [
        "./CorrBound/CorrBound_cpp/build/corrbound_parallel",
        str(n_runs),
        benchmark,
        str(n_queries),
        skip_ids_str,
        str(parallel_full_lattice)
    ]
    
    try:
        # Run the C++ program
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print("Program output:", result.stdout)
        
    except subprocess.CalledProcessError as e:
        print("Error running the program:", e)
        print("Program output:", e.output)
        print("Program error:", e.stderr)
        
def run_corrbound_full_queries():
    # execute the corrbound_full_queries executable
    cmd = [
        "./CorrBound/CorrBound_cpp/build/corrbound_full_queries"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print("Program output:", result.stdout)
        
    except subprocess.CalledProcessError as e:
        print("Error running the program:", e)
        print("Program output:", e.output)
        print("Program error:", e.stderr)

if __name__ == "__main__":
    
    if run_full_lattice:
        
        run_corrbound_full_lattice(
            n_runs=10,
            benchmark="joblight",
            n_queries=70,
            query_ids_skip=[],
            parallel_full_lattice=0
        )
        
    else:
        print("Running lpbound_full_queries (JobJoin)")
        run_corrbound_full_queries()
