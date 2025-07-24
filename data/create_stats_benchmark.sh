#!/bin/bash

createdb stats
psql stats -f postgres/stats/stats.sql
psql stats -f postgres/stats/stats_index.sql
psql stats -f postgres/stats/stats_load.sql
