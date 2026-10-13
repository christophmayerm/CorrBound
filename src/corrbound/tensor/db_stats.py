import duckdb
import numpy as np

from corrbound.config.paths import CorrBoundPaths

join_variables = {
    "users_id": {
        "users": ["Id"],
        "posts": ["OwnerUserId"],
        "posthistory": ["UserId"],
        "comments": ["UserId"],
        "votes": ["UserId"],
        "badges": ["UserId"],
    },
    "posts_id": {
        "posts": ["Id"],
        "postlinks": ["PostId", "RelatedPostId"],
        "posthistory": ["PostId"],
        "comments": ["PostId"],
        "votes": ["PostId"],
        "tags": ["ExcerptPostId"],
    },
}

relations_data_vars = {
    "badges": 
        ["date_histogram"],
    "comments": 
        ["creationdate_histogram", "score_mcv"],
    "postHistory":
        ["creationdate_histogram", "posthistorytypeid_mcv"],
    "postLinks":
        ["creationdate_histogram", "linktypeid_mcv"],
    "posts":
        ["answercount_histogram", "answercount_mcv",
         "commentcount_histogram", "commentcount_mcv",
         "creationdate_histogram", "favoritecount_histogram",
         "favoritecount_mcv", "posttypeid_mcv", "score_histogram",
         "score_mcv", "viewcount_histogram"
         ],
    "tags":
        ["count_histogram", "count_mcv"],
    "users":
        ["creationdate_histogram", "downvotes_histogram", "downvotes_mcv",
         "reputation_histogram", "upvotes_histogram",
         "upvotes_mcv", "views_histogram", "views_mcv"],
    "votes":
        ["bountyamount_histogram", "creationdate_histogram", "votetypeid_mcv"],
    }

join_var_relation_to_data_var = {
    ("users_id", "users"): "CreationDate",
    ("users_id", "posts"): "CreationDate",
    ("users_id", "posthistory"): "CreationDate",
    ("users_id", "comments"): "CreationDate",
    ("users_id", "votes"): "CreationDate",
    ("users_id", "badges"): "Date",
    ("posts_id", "posts"): "CreationDate",
    ("posts_id", "postlinks"): "CreationDate",
    ("posts_id", "posthistory"): "CreationDate",
    ("posts_id", "comments"): "CreationDate",
    ("posts_id", "votes"): "CreationDate",
    ("posts_id", "tags"): "Count",
}

map_rel_join_col_to_join_var = {
    ("users", "id"): "users_id",
    ("posts", "owneruserid"): "users_id",
    ("posthistory", "userid"): "users_id",
    ("comments", "userid"): "users_id",
    ("votes", "userid"): "users_id",
    ("badges", "userid"): "users_id",
    ("posts", "id"): "posts_id",
    ("postlinks", "postid"): "posts_id",
    ("postlinks", "relatedpostid"): "posts_id",
    ("posthistory", "postid"): "posts_id",
    ("comments", "postid"): "posts_id",
    ("votes", "postid"): "posts_id",
    ("tags", "excerptpostid"): "posts_id",
}


domain_sizes_join_variables = {"users_id": (-1, 55747, 55749), "posts_id": (1, 115378, 115378)}
shift_domain_variables = {"users_id": 1, "posts_id": -1}


def create_stats_database(base_path, name="stats.db"):
    # Create/connect to a new database file
    db_path = CorrBoundPaths.OUTPUT_DIR / "tensor_objs" / name
    con = duckdb.connect(str(db_path))

    # get all tables in the database
    tables = con.execute("SHOW TABLES").fetchall()

    # drop all tables in the database
    for table in tables:
        con.execute(f"DROP TABLE {table[0]}")

    # Dictionary mapping table names to their columns
    table_loads = {
        "users": ["Id", "Reputation", "CreationDate", "Views", "UpVotes", "DownVotes"],
        "posts": [
            "Id",
            "PostTypeId",
            "CreationDate",
            "Score",
            "ViewCount",
            "OwnerUserId",
            "AnswerCount",
            "CommentCount",
            "FavoriteCount",
            "LastEditorUserId",
        ],
        "postLinks": ["Id", "CreationDate", "PostId", "RelatedPostId", "LinkTypeId"],
        "postHistory": ["Id", "PostHistoryTypeId", "PostId", "CreationDate", "UserId"],
        "comments": ["Id", "PostId", "Score", "CreationDate", "UserId"],
        "votes": ["Id", "PostId", "VoteTypeId", "CreationDate", "UserId", "BountyAmount"],
        "badges": ["Id", "UserId", "Date"],
        "tags": ["Id", "Count", "ExcerptPostId"],
    }

    def get_column_format(file_path):
        # Read just the header to check column format
        df = duckdb.read_csv(file_path, sample_size=1)
        columns = df.columns
        # Return 'padded' for column00, 'simple' for column0, 'named' for proper headers
        if "column00" in columns:
            return "padded"
        elif "column0" in columns:
            return "simple"
        else:
            return "named"

    # Load each table into the database
    for table_name, columns in table_loads.items():
        try:
            file_path = f"{base_path}/{table_name}.csv"

            # Check column format and create appropriate rename expressions
            column_format = get_column_format(file_path)

            if column_format == "named":
                # CSV already has proper column names, use them directly
                sql = f"""
                CREATE TABLE {table_name} AS 
                SELECT *
                FROM read_csv('{file_path}', 
                    auto_detect=true,
                    strict_mode=false,
                    ignore_errors=true,
                    quote='"',
                    escape='"'
                )
                """
            else:
                # Need to rename generic column names
                if column_format == "padded":
                    rename_cols = [f"column{str(i).zfill(2)} as {col}" for i, col in enumerate(columns)]
                else:  # simple format
                    rename_cols = [f"column{i} as {col}" for i, col in enumerate(columns)]

                sql = f"""
                CREATE TABLE {table_name} AS 
                SELECT {', '.join(rename_cols)}
                FROM read_csv('{file_path}', 
                    auto_detect=true,
                    strict_mode=false,
                    ignore_errors=true,
                    quote='"',
                    escape='"'
                )
                """

            con.execute(sql)
            print(f"Successfully loaded {table_name}")

        except Exception as e:
            print(f"Error loading {table_name}: {str(e)}")
            # Print more detailed error information
            try:
                df = duckdb.read_csv(file_path, sample_size=1)
                print(f"Actual columns in {table_name}.csv: {df.columns}")
                print(f"Expected columns: {columns}")
                column_format = get_column_format(file_path)
                print(f"Detected column format: {column_format}")
                if column_format != "named":
                    if column_format == "padded":
                        rename_cols = [f"column{str(i).zfill(2)} as {col}" for i, col in enumerate(columns)]
                    else:
                        rename_cols = [f"column{i} as {col}" for i, col in enumerate(columns)]
                    print(f"Generated rename expressions: {rename_cols}")
            except:
                print(f"Could not read {file_path} for debugging")

    # Test the database
    print("\nTesting database:")
    result = con.execute(
        """
        SELECT table_name, COUNT(*) as row_count 
        FROM information_schema.tables 
        WHERE table_schema = 'main'
        GROUP BY table_name
        ORDER BY table_name;
    """
    )
    print("\nLoaded tables and their row counts:")
    print(result.fetchdf())

    # Example queries to validate relationships
    print("\nExample query - Top 5 users by reputation:")
    try:
        result = con.execute(
            """
            SELECT Id, Reputation, UpVotes, DownVotes
            FROM users
            WHERE Reputation IS NOT NULL
            ORDER BY Reputation DESC
            LIMIT 5
        """
        )
        print(result.fetchdf())
    except Exception as e:
        print(f"Error in users query: {e}")

    print("\nExample query - Posts with most comments:")
    try:
        result = con.execute(
            """
            SELECT p.Id, p.Score, p.CommentCount, COUNT(c.Id) as actual_comments
            FROM posts p
            LEFT JOIN comments c ON p.Id = c.PostId
            WHERE p.CommentCount > 0
            GROUP BY p.Id, p.Score, p.CommentCount
            ORDER BY p.CommentCount DESC
            LIMIT 5
        """
        )
        print(result.fetchdf())
    except Exception as e:
        print(f"Error in posts-comments query: {e}")

    print("\nExample query - Vote distribution:")
    try:
        result = con.execute(
            """
            SELECT VoteTypeId, COUNT(*) as vote_count
            FROM votes
            GROUP BY VoteTypeId
            ORDER BY vote_count DESC
            LIMIT 10
        """
        )
        print(result.fetchdf())
    except Exception as e:
        print(f"Error in votes query: {e}")

    # Close the connection
    con.close()


def dict_to_vector(dict_, domain_size_join_variable, offset_domain_size_join_variable):
    vector = np.zeros(domain_size_join_variable, dtype=int)
    for key, value in dict_.items():
        vector[key + offset_domain_size_join_variable] = value
    return vector


def get_degree_vector_relation_histogram_bucket(
    con,
    relation,
    join_variable,
    data_variable,
    lower,
    upper,
    domain_size_join_variable,
    offset_domain_size_join_variable,
    string=False,
    unbounded=False,
):

    if string:
        if (lower is not None) and (lower is not np.nan):
            # Convert date format from DD/MM/YYYY to YYYY-MM-DD if needed
            if ":" in str(lower):
                try:
                    date_parts = lower.split(" ")[0].split("/")
                    time_part = lower.split(" ")[1] if " " in lower else ""
                    # Convert DD/MM/YYYY to YYYY-MM-DD
                    reformatted_date = f"{date_parts[2]}-{date_parts[1]}-{date_parts[0]}"
                    lower = f"{reformatted_date} {time_part}".strip()
                except (IndexError, ValueError):
                    pass  # Keep original if conversion fails
            lower = f"'{lower}'"
        if (upper is not None) and (upper is not np.nan):
            # Convert date format from DD/MM/YYYY to YYYY-MM-DD if needed
            if ":" in str(upper):
                try:
                    date_parts = upper.split(" ")[0].split("/")
                    time_part = upper.split(" ")[1] if " " in upper else ""
                    # Convert DD/MM/YYYY to YYYY-MM-DD
                    reformatted_date = f"{date_parts[2]}-{date_parts[1]}-{date_parts[0]}"
                    upper = f"{reformatted_date} {time_part}".strip()
                except (IndexError, ValueError):
                    pass  # Keep original if conversion fails
            upper = f"'{upper}'"
    else:
        if (lower is not None) and (lower is not np.nan) and (lower != "nan"):
            lower = np.float64(lower)
        if (upper is not None) and (upper is not np.nan) and (upper != "nan"):
            upper = np.float64(upper)

    query = f"""
    SELECT {join_variable}, COUNT(*) as count
    FROM {relation}
    WHERE 
    """

    if unbounded:
        query += " 1 = 1 "
    else:
        if string:
            ranges = []
            if (lower is not None) and (lower is not np.nan) and (lower != "nan"):
                ranges.append(f" {data_variable} >= {lower}")  # inclusive, like db_joblight.py and the norms (sql_norms_computation.py)
            if (upper is not None) and (upper is not np.nan) and (upper != "nan"):
                ranges.append(f" {data_variable} <= {upper}")
            if len(ranges) > 0:
                query += " AND ".join(ranges)
        else:
            ranges = []
            if (lower is not None) and (np.isnan(lower) == False) and (lower != "nan"):
                ranges.append(f" {data_variable} >= {lower}")  # inclusive, like db_joblight.py and the norms (sql_norms_computation.py)
            if (upper is not None) and (np.isnan(upper) == False) and (upper != "nan"):
                ranges.append(f" {data_variable} <= {upper}")
            if len(ranges) > 0:
                query += " AND ".join(ranges)

    query += f"""
    AND {join_variable} IS NOT NULL
    GROUP BY {join_variable}
    ORDER BY 1 asc
    """
    #print(query)
    res = con.execute(query).fetchall()
    res = dict(res)

    res = dict_to_vector(res, domain_size_join_variable, offset_domain_size_join_variable)

    return res


def get_degree_vector_relation_mcv(
    con,
    relation,
    join_variable,
    data_variable,
    mcv,
    domain_size_join_variable,
    offset_domain_size_join_variable,
    string=False,
):

    if string:
        mcv = f"'{mcv}'"

    query = f"""
    SELECT {join_variable}, COUNT(*) as count
    FROM {relation}
    WHERE 1 = 1
    """
    if (mcv is not None) and (mcv != "nan") and (np.isnan(mcv) == False):
        query += f" AND {data_variable} = {mcv}"

    query += f"""
    AND {join_variable} IS NOT NULL
    GROUP BY {join_variable}
    ORDER BY 1 asc  
    """
    # print(query)
    res = con.execute(query).fetchall()
    res = dict(res)

    res = dict_to_vector(res, domain_size_join_variable, offset_domain_size_join_variable)

    return res
