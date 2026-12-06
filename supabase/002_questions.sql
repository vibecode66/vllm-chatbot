-- Question log. Run once in Supabase: SQL Editor -> New query -> paste -> Run.
create table if not exists questions (
  id           bigint generated always as identity primary key,
  asked_at     timestamptz not null default now(),
  username     text not null default '',
  question     text not null,
  search_query text not null default '',
  input_mode   text not null default 'typed',   -- typed | voice
  prompt_set   text not null default '',
  lecture_filter text not null default '',
  answer       text not null default '',
  not_found    boolean not null default false,
  top_score    float,
  sources      text not null default '',
  total_sec    float,
  model        text not null default '',
  error        text not null default ''
);
create index if not exists questions_asked_at_idx on questions (asked_at desc);

alter table questions enable row level security;
grant all on table questions to service_role;
grant all on all sequences in schema public to service_role;
