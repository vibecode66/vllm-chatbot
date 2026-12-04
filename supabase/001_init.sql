-- vLLM Lecture Chatbot schema. Run once in Supabase: SQL Editor -> New query -> paste -> Run.
create extension if not exists vector;

create table if not exists lectures (
  id          bigint generated always as identity primary key,
  lecture_no  int  not null unique,
  title       text not null,
  source_file text not null,
  file_hash   text not null,
  num_chunks  int  not null default 0,
  created_at  timestamptz not null default now()
);

create table if not exists sections (
  id          bigint generated always as identity primary key,
  lecture_id  bigint not null references lectures(id) on delete cascade,
  section_no  int  not null,
  title       text not null,
  summary     text not null default '',
  start_ts    text not null,
  end_ts      text not null,
  embedding   vector(1024)
);

create table if not exists chunks (
  id          bigint generated always as identity primary key,
  lecture_id  bigint not null references lectures(id) on delete cascade,
  section_id  bigint references sections(id) on delete set null,
  lecture_no  int  not null,
  chunk_no    int  not null,
  header      text not null,
  text        text not null,
  start_ts    text not null,
  end_ts      text not null,
  start_sec   int  not null,
  end_sec     int  not null,
  token_count int  not null,
  embed_model text not null,
  embedding   vector(1024) not null,
  unique (lecture_id, chunk_no)
);

create index if not exists chunks_embedding_hnsw
  on chunks using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
create index if not exists sections_embedding_hnsw
  on sections using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
create index if not exists chunks_lecture_idx on chunks (lecture_no, chunk_no);

-- Only the server (service key) touches these tables; block anon/public access.
alter table lectures enable row level security;
alter table sections enable row level security;
alter table chunks   enable row level security;

-- Vector search over chunks (HNSW).
create or replace function match_chunks(
  query_embedding vector(1024),
  match_count int default 30,
  filter_lecture int default null
) returns table (id bigint, similarity float)
language sql stable as $$
  select c.id, 1 - (c.embedding <=> query_embedding) as similarity
  from chunks c
  where filter_lecture is null or c.lecture_no = filter_lecture
  order by c.embedding <=> query_embedding
  limit match_count;
$$;

-- Vector search over section summaries.
create or replace function match_sections(
  query_embedding vector(1024),
  match_count int default 2
) returns table (id bigint, lecture_no int, title text, summary text,
                 start_ts text, end_ts text, similarity float)
language sql stable as $$
  select s.id, l.lecture_no, s.title, s.summary, s.start_ts, s.end_ts,
         1 - (s.embedding <=> query_embedding) as similarity
  from sections s join lectures l on l.id = s.lecture_id
  where s.embedding is not null
  order by s.embedding <=> query_embedding
  limit match_count;
$$;

-- Newer Supabase projects don't grant the server (service_role) key access to tables created in SQL.
grant usage on schema public to service_role;
grant all on all tables in schema public to service_role;
grant all on all sequences in schema public to service_role;
grant execute on all functions in schema public to service_role;
