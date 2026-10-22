import duckdb

FILES = "data/raw/parts/*.parquet"

duckdb.sql("""
    COPY( 
        SELECT player, COUNT(*) AS games
         FROM(
            SELECT white AS player FROM 'data/raw/parts/*.parquet'
            UNION ALL
            SELECT black AS player FROM 'data/raw/parts/*.parquet'
         )
         GROUP BY player
         HAVING COUNT(*) > 5
    ) TO 'data/processed/players.parquet' (FORMAT PARQUET)
""")