import pandas as pd
import json
import os
import itertools
from itertools import *
from ortools.linear_solver import pywraplp
import sys

def get_all_variables(path, file):

    query_vars = []
    dict_vars = {}
    start = 0
    
    counter_vars = 0
    
    with open(path + file) as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.replace('0MI_IDX', '0MI.IDX')
        if line.startswith('Bounds'):
            start = 1
            continue
        if line.startswith('End'):
            break
        
        # replace multiple spaces in succession with a single space
        if start:
            var = line.split('<=')[1]
            var = var.strip()
            var_elem = var.split('_')
            # remove h
            var_elem = [v for v in var_elem if v != 'h']
            # sort the variable elements
            var_elem = sorted(var_elem)
            var = "h_" + "_".join(var_elem)
            dict_vars[str(counter_vars)] = var
            
            q_vars_split = var.split('_')
            # remove h
            q_vars_split = [q for q in q_vars_split if q != 'h']
            query_vars += q_vars_split
            
            counter_vars += 1
            
    query_vars = list(set(query_vars))
    return query_vars, dict_vars
        
def get_vars_from_stats(path, file):
    
    lines = []
    all_vars = []
    with open(path + file) as f:
        lines = f.readlines()
        
    for line in lines:
        l = line.replace('0MI_IDX', '0MI.IDX')
        l = l.strip()

        if l.startswith('Statistics_Ineq') or l.startswith('Dot_Product_Ineq'):
            vars = l.split(":")[1].split("<=")[0].strip()
            vars = vars.split(" ")
            vars = ["h" + v for v in vars if v.find("_") != -1]
            all_vars.extend(vars)
    
    all_vars = list(set(all_vars))
    return all_vars

def get_stats_ineq(path, file, dict_vars):
    
    stats_ineq = {}
    start = 0
    counter_ineq = 0
    
    with open(path + file) as f:
        lines = f.readlines()
    
    counter_inner_prod_ineq = 0
    for line in lines:
        line = line.replace('0MI_IDX', '0MI.IDX')
        if line.startswith('Subject to'):
            start = 1
            continue
        
        if start and line.strip().startswith('Statistics_Ineq'):
            #print(line)
            name = line.split('__')[0].strip()
            p = line.split('_|_')[1]#.split(',')[0].strip()
            p = float(p)
            
            ineq = line.split(':')[1]
            
            rhs = ineq.split("<=")[1]
            rhs = rhs.strip()
            rhs = float(rhs)
            
            lhs = ineq.split("<=")[0]
            lhs = lhs.strip()
            
            if p == 1.0:
                lhs = lhs.split(' ')
                factor_ = lhs[0].strip()
                factor_ = float(factor_)
                
                variable_ = "h" + lhs[1].strip()
                var_id = dict_vars[variable_]
                stats_ineq[name] = {"lower_greater": "L", "variables": {var_id: factor_}, "rhs": rhs, "id": counter_ineq}
                                    
            elif p == float('inf'):
                # check if p is infinity
                factor_1 = 1.0
                factor_2 = -1.0
                
                variable_1 = "h" + lhs.split(' ')[1].strip()
                variable_2 = "h" + lhs.split(' ')[3].strip()
                
                if variable_2.replace("h_","").find(variable_1.replace('h_', '')) != -1:
                    temp = variable_1
                    variable_1 = variable_2
                    variable_2 = temp
                                
                stats_ineq[name] = {"lower_greater": "L", "variables": {dict_vars[variable_1]: factor_1, dict_vars[variable_2]: factor_2}, "rhs": rhs, "id": counter_ineq}
            else:
                factor_1 = p 
                factor_2 = (p - 1.0) * -1.0

                variable_1 = "h" + lhs.split(' ')[1].strip()
                variable_2 = "h" + lhs.split(' ')[3].strip()
                
                if variable_2.replace("h_","").find(variable_1.replace('h_', '')) != -1:
                    temp = variable_1
                    variable_1 = variable_2
                    variable_2 = temp
                
                stats_ineq[name] = {"lower_greater": "L", "variables": {dict_vars[variable_1]: factor_1, dict_vars[variable_2]: factor_2}, "rhs": rhs, "id": counter_ineq}
        
        elif start and line.strip().startswith('Dot_Product_Ineq'):
            print(line)
            lhs = line.split(':')[1].strip().split("<=")[0].strip()
            rhs = line.split('<=')[1].strip()
            rhs = float(rhs)
            
            name = "Dot_Product_Ineq._" + str(counter_inner_prod_ineq)
            
            lhs_els = lhs.split(' ')
            print(lhs_els)
            len_ = int(len(lhs_els) / 2)
            print(len_)
            dict_variables_inner = {}
            for i in range(0, len_):
                dict_variables_inner[dict_vars["h" + lhs_els[i*2+1].strip()]] = float(lhs_els[i*2].strip())
            
            stats_ineq[name] = {"lower_greater": "L", "variables": dict_variables_inner, "rhs": rhs, "id": counter_ineq}
            counter_inner_prod_ineq += 1
        counter_ineq += 1
        
    return stats_ineq
            
def get_relation_vars(path, file):
    
    lines = []
    relation_vars = []
    with open(path + file) as f:
        lines = f.readlines()
        
    for line in lines:
        l = line.replace('0MI_IDX', '0MI.IDX')
        l = l.strip()

        if l.startswith('Statistics_Ineq') or l.startswith('Dot_Product_Ineq'):
            vars = l.split(":")[1].split("<=")[0].strip()
            vars = vars.split(" ")
            vars = ["h" + v for v in vars if v.startswith("_")]
            # get the largest variable
            vars = sorted(vars, key=lambda x: len(x), reverse=True)

            relation_vars.append(vars[0])
            
    
    relation_vars = list(set(relation_vars))
    return relation_vars

def variable_to_set(var):
    
    var = var.replace("h_", "")
    var = var.split('_')
    return set(var)

def V_less_x(V_set, x_set):
    
    V_less_x = V_set - x_set
    
    return V_less_x

def get_variable_dict(path, file):
    
    all_vars = get_vars_from_stats(path, file)
    # sort the variables
    all_vars = sorted(all_vars)
    
    dict_vars = {}
    counter_vars = 0
    for var in all_vars:
        dict_vars[var] = counter_vars
        counter_vars += 1
        
    return dict_vars

def get_elemental_monotonicities(relation_vars, dict_vars):
    
    dict_monotonicities = {}
    counter = 0
    for rel_var in relation_vars:
        rel_var_ = rel_var.replace("h_", "")
        rel_var_ = rel_var_.split('_')
        rel_var_set = set(rel_var_)
        
        for var in rel_var_set:
            V_less_x_set = V_less_x(rel_var_set, set([var]))
            V_less_x_list = list(V_less_x_set)
            V_less_x_list = sorted(V_less_x_list)
            V_less_x_var = "h_" + "_".join(V_less_x_list)
            
            # if V_less_x_var is not in the dictionary, add it
            if V_less_x_var not in dict_vars:
                dict_vars[V_less_x_var] = len(dict_vars)
                
            variables = {dict_vars[rel_var]: +1, dict_vars[V_less_x_var]: -1} 
            name_ = f'Monotonicity_Ineq._{counter}'
            
            dict_monotonicities[name_] = {'lower_greater': 'G', 'variables': variables, 'rhs': 0.0, 'id': counter}
            
            counter += 1
            
    return dict_vars, dict_monotonicities

def get_additivities(relation_vars, dict_vars):
    
    dict_additivities = {}
    counter = 0
    for rel_var in relation_vars:
        rel_var_ = rel_var.replace("h_", "")
        rel_var_ = rel_var_.split('_')
        rel_var_set = set(rel_var_)
        
        variables = {}
        for var in rel_var_set:
            var_ = "h_" + var
            
            if var_ not in dict_vars:
                dict_vars[var_] = len(dict_vars)
            
            variables[dict_vars[var_]] = -1.0
        
        variables[dict_vars[rel_var]] = 1.0
        name = f'Additivity_Ineq._{counter}'
        dict_additivities[name] = {'lower_greater': 'L', 'variables': variables, 'rhs': 0.0, 'id': counter}
        
        counter += 1
    
    for rel_var in relation_vars:
        rel_var_ = rel_var.replace("h_", "")
        rel_var_ = rel_var_.split('_')
        rel_var_set = set(rel_var_)
        
        
        for var in rel_var_set:
            
            var_ = "h_" + var
            
            if var_ in rel_var:
                
                variables = {}
                variables[dict_vars[rel_var]] =  1.0
                variables[dict_vars[var_]] = -1.0
                name = f'Additivity_Ineq._{counter}'
                dict_additivities[name] = {'lower_greater': 'G', 'variables': variables, 'rhs': 0.0, 'id': counter}
        
        counter += 1
    
    return dict_vars, dict_additivities

def get_submod_optimized(relation_variables, dict_vars):
    
    dict_optimized = {}
    
    all_vars = list(dict_vars.keys())
    join_vars = [v for v in all_vars if len(v) == 3]
    
    all_query_vars = [v.replace("h_", "").split("_") for v in relation_variables]   
    all_query_vars += [v.replace("h_", "").split("_") for v in join_vars]
    # flatten the list
    all_query_vars = list(itertools.chain(*all_query_vars))
    all_query_vars = list(set(all_query_vars))
    # sort the list
    all_query_vars.sort()
    query_entropy = "h_" + "_".join(all_query_vars)
    
    dict_vars[query_entropy] = len(dict_vars)

    variables = {dict_vars[query_entropy]: -1.0}
    # add all relation variables with a coefficient of 1
    for v in relation_variables:
        variables[dict_vars[v]] = 1.0
    

    # add all join variables with a coefficient of -1
    query_join_vars = [v.replace("h_", "") for v in join_vars]
    dict_query_join_vars_count = {}
    for jv in query_join_vars:
        dict_query_join_vars_count[jv] = -1
        for rv in relation_variables:
            if "_" + jv in rv:
                dict_query_join_vars_count[jv] += 1
    
    for v in join_vars:
        variables[dict_vars[v]] = dict_query_join_vars_count[v.replace("h_", "")] * -1.0

    name_ = "Submod_optimized"
    dict_optimized[name_] = {'lower_greater': 'G', 'variables': variables, 'rhs': 0.0, 'id': 0}

    return dict_optimized

def lbound_berge_all_constraints(path, file):
    print("File: ", file)
    print("Path: ", path)
    rel_vars = get_relation_vars(path, file)

    dict_vars = get_variable_dict(path, file)
    dict_vars, dict_monotonicities = get_elemental_monotonicities(rel_vars, dict_vars)
    dict_vars, dict_additivities = get_additivities(rel_vars, dict_vars)
    dict_stats_ineq = get_stats_ineq(path, file, dict_vars)
    dict_optimized = get_submod_optimized(rel_vars, dict_vars)

    # merge dict_monotonicities, dict_additivities, dict_stats_ineq, dict_optimized
    dict_monotonicities_additivities_optim = {**dict_monotonicities, **dict_additivities, **dict_optimized}
    
    return dict_monotonicities_additivities_optim, dict_stats_ineq, dict_vars
