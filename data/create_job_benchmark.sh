#!/bin/bash

# create the database
createdb imdb
psql imdb -f postgres/imdb/schema.sql
psql imdb -f postgres/imdb/imdb_create.sql
psql imdb -f postgres/imdb/fkindexes.sql
psql postgres -f postgres/imdb/CreateJOBLightDB.sql
psql postgres -f postgres/imdb/CreateJOBLightRangesDB.sql
psql postgres -f postgres/imdb/CreateJOBMDB.sql
