begin;
create schema if not exists credit_stats;
revoke all on schema credit_stats from public, anon, authenticated;
create table if not exists credit_stats.daily (
  day date not null, event text not null check (event in ('Low','Moderate','High','Very high')),
  uses bigint not null default 1, primary key (day,event)
);
alter table credit_stats.daily enable row level security;
revoke all on credit_stats.daily from public, anon, authenticated;
create or replace function public.credit_increment(kind text)
returns void language sql security definer set search_path = '' as $$
  insert into credit_stats.daily as d(day,event) values (current_date,kind)
  on conflict (day,event) do update set uses=d.uses+1;
  delete from credit_stats.daily where day < current_date - 90;
$$;
revoke execute on function public.credit_increment(text) from public, anon, authenticated;
grant execute on function public.credit_increment(text) to service_role;
commit;
