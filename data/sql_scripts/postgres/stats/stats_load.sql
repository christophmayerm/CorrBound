-- STATS CSV import. Replace @STATS_DIR@ by the CSV directory, e.g.
--   sed "s#@STATS_DIR@#$PWD/data/datasets/stats#g" stats_load.sql | psql -d stats
\copy badges from '@STATS_DIR@/badges.csv' with CSV header;
\copy comments from '@STATS_DIR@/comments.csv' with CSV header;
\copy users from '@STATS_DIR@/users.csv' with CSV header;
\copy tags from '@STATS_DIR@/tags.csv' with CSV header;
\copy posts from '@STATS_DIR@/posts.csv' with CSV header;
\copy votes from '@STATS_DIR@/votes.csv' with CSV header;
\copy posthistory from '@STATS_DIR@/postHistory.csv' with CSV header;
\copy postlinks from '@STATS_DIR@/postLinks.csv' with CSV header;
